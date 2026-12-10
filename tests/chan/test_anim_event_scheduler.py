from panda3d.core import AnimEventScheduler
import math


def drain(sched):
    events = []
    while True:
        result = sched.poll_event()
        if not result:
            break
        events.append(result)
    return events


def test_scheduler_fires_events_in_interval():
    sched = AnimEventScheduler(1.0)
    assert sched.add_event("a", 0.1)
    assert sched.add_event("b", 0.2)
    assert sched.add_event("c", 0.9)

    # Several events within a single frame all fire, in time order.
    assert sched.advance_to(0.5) == 2
    assert drain(sched) == ["a", "b"]

    # An event exactly on the final frame fires, exactly once.
    assert sched.advance_to(1.0) == 1
    assert sched.advance_to(1.0) == 0
    assert drain(sched) == ["c"]


def test_scheduler_time_scale():
    # Whatever the play rate, every event fires exactly once, in order.
    for rate in (0.25, 1.0, 2.5):
        sched = AnimEventScheduler(4.0)
        for i in range(16):
            assert sched.add_event("e%d" % i, 4.0 * (i + 0.5) / 16.0)

        fired = []
        local = 0.0
        while local < 4.0:
            local = min(4.0, local + rate / 60.0)
            sched.advance_to(local)
            fired.extend(drain(sched))

        assert fired == ["e%d" % i for i in range(16)]


def test_scheduler_rejects_invalid_input():
    sched = AnimEventScheduler(1.0)
    assert sched.add_event("ok", 0.5)

    assert not sched.set_duration(-1.0)
    assert not sched.set_duration(math.nan)
    assert sched.get_duration() == 1.0

    assert not sched.add_event("", 0.5)
    assert not sched.add_event("neg", -0.5)
    assert not sched.add_event("late", 1.5)
    assert not sched.add_event("nan", math.nan)
    assert sched.num_events == 1
    assert sched.num_rejected_events == 4

    assert sched.advance_to(math.nan) == -1
    assert sched.position == 0.0
    assert sched.num_invalid_updates == 3

    assert sched.advance_to(1.0) == 1
    assert drain(sched) == ["ok"]


def test_scheduler_queue_cap():
    sched = AnimEventScheduler(1.0)
    sched.max_pending_events = 2
    for i in range(5):
        assert sched.add_event("e%d" % i, (i + 0.5) / 5.0)

    assert sched.advance_to(1.0) == 5
    assert sched.num_pending_events == 2
    assert sched.num_dropped_events == 3
    assert drain(sched) == ["e0", "e1"]


def test_scheduler_reset_rearms_events():
    sched = AnimEventScheduler(1.0)
    assert sched.add_event("a", 0.5)
    assert sched.advance_to(1.0) == 1
    assert sched.advance_to(1.0) == 0

    sched.reset(0.0)
    assert sched.advance_to(1.0) == 1
    assert drain(sched) == ["a", "a"]
