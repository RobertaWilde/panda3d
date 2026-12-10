/**
 * @file animEventScheduler.cxx
 * @author panda3d
 * @date 2026-12-10
 */

#include "animEventScheduler.h"
#include "config_chan.h"

#include "cmath.h"

TypeHandle AnimEventScheduler::_type_handle;

/**
 * Returns true if the given time is finite (neither NaN nor infinity).
 * std::isfinite cannot be relied upon here, because Panda3D is compiled
 * with -ffast-math, which makes it always return true.
 */
static bool
is_valid_time(double time) {
  return !cnan(time) && !cinf(time);
}

/**
 * Creates a scheduler for an animation of the given duration.  An invalid
 * (negative or non-finite) duration is rejected observably and replaced
 * with 0.
 */
AnimEventScheduler::
AnimEventScheduler(double duration) :
  _events_sorted(true),
  _duration(0.0),
  _position(0.0),
  _max_pending_events((size_t)std::max(anim_event_queue_limit.get_value(), 0)),
  _num_rejected_events(0),
  _num_dropped_events(0),
  _num_invalid_updates(0)
{
  if (duration != 0.0) {
    set_duration(duration);
  }
}

/**
 *
 */
AnimEventScheduler::
~AnimEventScheduler() {
}

/**
 * Sets the duration of the animation, in the caller's time units.  Events
 * must lie within [0, duration], so the duration should be set before
 * adding events.
 *
 * Returns false (observably, also incrementing the invalid-update counter)
 * if the duration is negative or non-finite; in this case the previous
 * duration is retained.
 */
bool AnimEventScheduler::
set_duration(double duration) {
  if (!is_valid_time(duration) || duration < 0.0) {
    chan_cat.warning()
      << "AnimEventScheduler: rejecting invalid duration " << duration << "\n";
    MutexHolder holder(_lock);
    ++_num_invalid_updates;
    return false;
  }
  MutexHolder holder(_lock);
  _duration = duration;
  if (_position > duration) {
    _position = duration;
  }
  return true;
}

/**
 * Registers a named event at the given animation-local time.  Multiple
 * events may share the same time; they will all fire, in insertion order.
 *
 * Events with an empty name, or whose time is non-finite or lies outside
 * [0, duration]--as may result from corrupted animation data--are rejected
 * observably: the call returns false, a warning is logged, and the
 * rejected-event counter is incremented.
 */
bool AnimEventScheduler::
add_event(const std::string &name, double time) {
  MutexHolder holder(_lock);
  if (name.empty() || !is_valid_time(time) || time < 0.0 || time > _duration) {
    ++_num_rejected_events;
    chan_cat.warning()
      << "AnimEventScheduler: rejecting event \"" << name
      << "\" at invalid time " << time << " (duration " << _duration << ")\n";
    return false;
  }
  Event event;
  event._name = name;
  event._time = time;
  _events.push_back(event);
  _events_sorted = false;
  return true;
}

/**
 * Removes all registered events.  Events that have already been fired and
 * are still waiting in the pending queue are not affected.
 */
void AnimEventScheduler::
clear_events() {
  MutexHolder holder(_lock);
  _events.clear();
  _events_sorted = true;
}

/**
 * Returns the name of the nth registered event, in time-sorted order, or
 * the empty string if n is out of range.
 */
std::string AnimEventScheduler::
get_event_name(size_t n) const {
  MutexHolder holder(_lock);
  consider_sort();
  if (n >= _events.size()) {
    return std::string();
  }
  return _events[n]._name;
}

/**
 * Returns the time of the nth registered event, in time-sorted order, or
 * 0 if n is out of range.
 */
double AnimEventScheduler::
get_event_time(size_t n) const {
  MutexHolder holder(_lock);
  consider_sort();
  if (n >= _events.size()) {
    return 0.0;
  }
  return _events[n]._time;
}

/**
 * Repositions the playhead without firing any events, and re-arms all
 * events, beginning a new play-through: every event may fire again.  The
 * animation system should call this whenever the playhead is
 * discontinuously repositioned: on (re)start, on seek, and at loop or
 * pingpong boundaries.
 *
 * The position is clamped to [0, duration].  Returns false (observably) if
 * the position is non-finite; in this case the playhead is left unchanged
 * and no events are re-armed.
 */
bool AnimEventScheduler::
reset(double position) {
  if (!is_valid_time(position)) {
    chan_cat.warning()
      << "AnimEventScheduler: rejecting non-finite reset position "
      << position << "\n";
    MutexHolder holder(_lock);
    ++_num_invalid_updates;
    return false;
  }
  MutexHolder holder(_lock);
  _position = clamp_time(position);
  for (Event &event : _events) {
    event._fired = false;
  }
  return true;
}

/**
 * Advances the playhead to the given animation-local time, firing every
 * not-yet-fired event whose time lies in the closed interval between the
 * previous position and the new one.  See the class comment for the
 * precise firing semantics.
 *
 * The time is clamped to [0, duration].  Returns the number of events
 * fired, or -1 (observably, also incrementing the invalid-update counter)
 * if the presented time is non-finite; in this case no events are fired
 * and the playhead is left unchanged.
 */
int AnimEventScheduler::
advance_to(double time) {
  EventHandler handler;
  pvector<std::string> handler_events;
  int num_fired = 0;

  {
    MutexHolder holder(_lock);

    if (!is_valid_time(time)) {
      ++_num_invalid_updates;
      chan_cat.warning()
        << "AnimEventScheduler: rejecting non-finite advance time "
        << time << "\n";
      return -1;
    }

    consider_sort();

    double to = clamp_time(time);
    double from = _position;
    bool forward = (to >= from);

    // The closed interval between from and to, as the index range [lo, hi).
    size_t lo = lower_index(_events, std::min(from, to));
    size_t hi = upper_index(_events, std::max(from, to));

    _position = to;

    if (lo != hi) {
      handler = _handler;
      size_t count = hi - lo;
      if (handler != nullptr) {
        handler_events.reserve(count);
      }
      // Visit the events in the order the playhead encounters them.
      for (size_t step = 0; step < count; ++step) {
        size_t i = forward ? (lo + step) : (hi - 1 - step);
        Event &event = _events[i];
        if (event._fired) {
          continue;
        }
        event._fired = true;
        ++num_fired;
        if (handler != nullptr) {
          // Deliver directly to the handler, outside the lock (below).
          handler_events.push_back(event._name);
        } else if (_queue.size() < _max_pending_events) {
          _queue.push_back(event._name);
        } else {
          ++_num_dropped_events;
        }
      }
    }
  }

  // Invoke the handler only after releasing the lock, so that the handler
  // may safely call back into the scheduler.
  if (handler != nullptr) {
    for (const std::string &name : handler_events) {
      handler(name);
    }
  }

  return num_fired;
}

/**
 * Removes and returns the name of the oldest fired event in the pending
 * queue, or the empty string if the queue is empty.  (Event names are
 * never empty; see add_event().)
 */
std::string AnimEventScheduler::
poll_event() {
  MutexHolder holder(_lock);
  if (_queue.empty()) {
    return std::string();
  }
  std::string event_name = _queue.front();
  _queue.pop_front();
  return event_name;
}

/**
 * Discards all fired events currently waiting in the pending queue.
 */
void AnimEventScheduler::
clear_pending_events() {
  MutexHolder holder(_lock);
  _queue.clear();
}

/**
 * Sets the hard cap on the number of fired events that may accumulate in
 * the pending queue.  Events fired while the queue is full are dropped and
 * counted by get_num_dropped_events().
 */
void AnimEventScheduler::
set_max_pending_events(size_t max_pending_events) {
  MutexHolder holder(_lock);
  _max_pending_events = max_pending_events;
}

/**
 * Installs a handler that receives each fired event directly, outside the
 * internal lock, instead of the event being queued.
 */
void AnimEventScheduler::
set_event_handler(const EventHandler &handler) {
  MutexHolder holder(_lock);
  _handler = handler;
}

/**
 * Removes a handler previously installed with set_event_handler(), so that
 * fired events are queued again.
 */
void AnimEventScheduler::
clear_event_handler() {
  MutexHolder holder(_lock);
  _handler = nullptr;
}

/**
 *
 */
void AnimEventScheduler::
output(std::ostream &out) const {
  MutexHolder holder(_lock);
  out << "AnimEventScheduler(duration " << _duration << ", "
      << _events.size() << " events, position " << _position << ", "
      << _queue.size() << " pending)";
}

/**
 * Sorts the events by time if any have been added since the last sort.
 * Requires the lock to be held.
 */
void AnimEventScheduler::
consider_sort() const {
  if (!_events_sorted) {
    std::stable_sort(_events.begin(), _events.end());
    _events_sorted = true;
  }
}

/**
 * Returns the index of the first event whose time is not less than the
 * given time.  Requires the events to be sorted.
 */
size_t AnimEventScheduler::
lower_index(const pvector<Event> &events, double time) {
  size_t lo = 0;
  size_t hi = events.size();
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (events[mid]._time < time) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Returns the index of the first event whose time is greater than the
 * given time.  Requires the events to be sorted.
 */
size_t AnimEventScheduler::
upper_index(const pvector<Event> &events, double time) {
  size_t lo = 0;
  size_t hi = events.size();
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (events[mid]._time <= time) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}
