/**
 * @file animEventScheduler.I
 * @author panda3d
 * @date 2026-12-10
 */

/**
 * Returns the duration of the animation, in the caller's time units.
 */
INLINE double AnimEventScheduler::
get_duration() const {
  MutexHolder holder(_lock);
  return _duration;
}

/**
 * Returns the number of registered events.
 */
INLINE size_t AnimEventScheduler::
get_num_events() const {
  MutexHolder holder(_lock);
  return _events.size();
}

/**
 * Returns the current playhead position as seen by the scheduler.
 */
INLINE double AnimEventScheduler::
get_position() const {
  MutexHolder holder(_lock);
  return _position;
}

/**
 * Returns the number of fired events currently waiting in the queue.
 */
INLINE size_t AnimEventScheduler::
get_num_pending_events() const {
  MutexHolder holder(_lock);
  return _queue.size();
}

/**
 * Returns the hard cap on the number of queued fired events.
 */
INLINE size_t AnimEventScheduler::
get_max_pending_events() const {
  MutexHolder holder(_lock);
  return _max_pending_events;
}

/**
 * Returns the number of events that have been rejected by add_event()
 * because of invalid (non-finite or out-of-range) times.
 */
INLINE size_t AnimEventScheduler::
get_num_rejected_events() const {
  MutexHolder holder(_lock);
  return _num_rejected_events;
}

/**
 * Returns the number of fired events that were dropped because the pending
 * queue was already full.
 */
INLINE size_t AnimEventScheduler::
get_num_dropped_events() const {
  MutexHolder holder(_lock);
  return _num_dropped_events;
}

/**
 * Returns the number of invalid time updates (non-finite times passed to
 * advance_to() or reset(), or invalid durations passed to set_duration())
 * that have been rejected.
 */
INLINE size_t AnimEventScheduler::
get_num_invalid_updates() const {
  MutexHolder holder(_lock);
  return _num_invalid_updates;
}

/**
 * Clamps an animation-local time to the valid [0, duration] range.
 * Assumes the time is finite and the lock is held.
 */
INLINE double AnimEventScheduler::
clamp_time(double time) const {
  return std::min(std::max(time, 0.0), _duration);
}

INLINE std::ostream &
operator << (std::ostream &out, const AnimEventScheduler &scheduler) {
  scheduler.output(out);
  return out;
}
