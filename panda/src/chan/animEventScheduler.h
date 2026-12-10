/**
 * @file animEventScheduler.h
 * @author panda3d
 * @date 2026-12-10
 */

#ifndef ANIMEVENTSCHEDULER_H
#define ANIMEVENTSCHEDULER_H

#include "pandabase.h"

#include "typedReferenceCount.h"
#include "pmutex.h"
#include "mutexHolder.h"
#include "pvector.h"
#include "pdeque.h"

#include <algorithm>
#include <functional>

/**
 * A scheduler that fires named events as the playhead of an animation
 * advances.  This is intended to be driven directly by the animation
 * system: the owner calls reset() when the animation is (re)positioned and
 * advance_to() every frame with the current animation-local time, and the
 * scheduler reports every event whose time the playhead has reached or
 * crossed since the previous call--exactly once each per play-through, in
 * the order the playhead encounters them.
 *
 * All times are expressed in caller-defined units (seconds or frames), but
 * the same units must be used for the duration, the event times, and the
 * times presented to reset()/advance_to().  Because the scheduler works in
 * animation-local time, any time scale (play rate) applied by the caller is
 * inherently accounted for: only the mapped, animation-local time is ever
 * presented to the scheduler.
 *
 * The precise firing rules are:
 *
 * - advance_to(t) fires every not-yet-fired event whose time lies in the
 *   closed interval between the previous position and t, inclusive of both
 *   endpoints.  Events are delivered in ascending time order when the
 *   playhead moved forward, or descending time order when it moved
 *   backward.
 * - Each event fires at most once per play-through: a fired event is
 *   marked, and will not fire again until reset() is called.  reset(p)
 *   repositions the playhead to p without firing anything and re-arms all
 *   events, beginning a new play-through.  The animation system should
 *   call reset() whenever the playhead is discontinuously repositioned:
 *   on (re)start, on seek, and at loop or pingpong boundaries.
 *
 * In particular, an event exactly on the final frame fires when the
 * playhead reaches the end of the animation, several events within a
 * single frame all fire (in time order, then insertion order), and no
 * event fires twice at the seam between two consecutive advances, no
 * matter how large or small the frame steps are.  To loop an animation,
 * call advance_to(duration) (which fires the final-frame events), then
 * reset(0), then continue advancing.
 *
 * Times presented to advance_to() and reset() are clamped to the valid
 * [0, duration] range.  Non-finite times (NaN or infinity), negative
 * durations, and events outside [0, duration] (for instance from corrupted
 * animation data) are rejected observably: the call returns a failure
 * indication, a warning is logged, and a rejection counter is incremented.
 * The scheduler itself is never left in an inconsistent state.
 *
 * Fired events are delivered in one of two ways: they are appended to a
 * bounded queue that the owner drains with poll_event(), or, if an event
 * handler has been installed with set_event_handler(), they are delivered
 * directly to the handler (outside the internal lock) and nothing is
 * queued.  The queue has a hard cap; events fired while the queue is full
 * are dropped and counted by get_num_dropped_events().
 *
 * All methods are safe to call concurrently from multiple threads.  In
 * particular, if several threads advance the same scheduler--as happens
 * when the pipelined animation system updates the same animation from
 * different pipeline stages--each event is fired exactly once collectively
 * per play-through, with no data races, no duplicates, and no omissions,
 * regardless of how the presented times interleave.
 */
class EXPCL_PANDA_CHAN AnimEventScheduler : public TypedReferenceCount {
PUBLISHED:
  explicit AnimEventScheduler(double duration = 0.0);
  virtual ~AnimEventScheduler();

  bool set_duration(double duration);
  INLINE double get_duration() const;

  bool add_event(const std::string &name, double time);
  void clear_events();
  INLINE size_t get_num_events() const;
  std::string get_event_name(size_t n) const;
  double get_event_time(size_t n) const;

  bool reset(double position = 0.0);
  int advance_to(double time);
  INLINE double get_position() const;

  std::string poll_event();
  void clear_pending_events();
  INLINE size_t get_num_pending_events() const;

  void set_max_pending_events(size_t max_pending_events);
  INLINE size_t get_max_pending_events() const;

  INLINE size_t get_num_rejected_events() const;
  INLINE size_t get_num_dropped_events() const;
  INLINE size_t get_num_invalid_updates() const;

  void output(std::ostream &out) const;

  MAKE_PROPERTY(duration, get_duration, set_duration);
  MAKE_PROPERTY(position, get_position);
  MAKE_PROPERTY(num_events, get_num_events);
  MAKE_PROPERTY(num_pending_events, get_num_pending_events);
  MAKE_PROPERTY(max_pending_events, get_max_pending_events,
                set_max_pending_events);
  MAKE_PROPERTY(num_rejected_events, get_num_rejected_events);
  MAKE_PROPERTY(num_dropped_events, get_num_dropped_events);
  MAKE_PROPERTY(num_invalid_updates, get_num_invalid_updates);

public:
  // A handler installed here receives each fired event directly, outside
  // the internal lock, instead of the event being queued.  This interface
  // is not available to Python.
  typedef std::function<void (const std::string &event_name)> EventHandler;
  void set_event_handler(const EventHandler &handler);
  void clear_event_handler();

private:
  // One named event at a particular animation-local time.  _fired is set
  // when the event has fired during the current play-through; reset()
  // clears it again.
  struct Event {
    std::string _name;
    double _time;
    bool _fired = false;

    bool operator < (const Event &other) const {
      return _time < other._time;
    }
  };

  // All of the private methods require _lock to be held by the caller.
  void consider_sort() const;
  static size_t lower_index(const pvector<Event> &events, double time);
  static size_t upper_index(const pvector<Event> &events, double time);
  INLINE double clamp_time(double time) const;

private:
  mutable Mutex _lock;

  // The animation-local times of all registered events, sorted by time
  // whenever _events_sorted is true.
  mutable pvector<Event> _events;
  mutable bool _events_sorted;

  double _duration;

  // The current playhead position.
  double _position;

  // The bounded queue of fired events awaiting poll_event().
  pdeque<std::string> _queue;
  size_t _max_pending_events;

  // If non-null, fired events are delivered here instead of being queued.
  EventHandler _handler;

  // Observable rejection/drop counters.
  size_t _num_rejected_events;
  size_t _num_dropped_events;
  size_t _num_invalid_updates;

public:
  virtual TypeHandle get_type() const {
    return get_class_type();
  }
  virtual TypeHandle force_init_type() {init_type(); return get_class_type();}

  static TypeHandle get_class_type() {
    return _type_handle;
  }
  static void init_type() {
    TypedReferenceCount::init_type();
    register_type(_type_handle, "AnimEventScheduler",
                  TypedReferenceCount::get_class_type());
  }

private:
  static TypeHandle _type_handle;
};

INLINE std::ostream &operator << (std::ostream &out, const AnimEventScheduler &scheduler);

#include "animEventScheduler.I"

#endif
