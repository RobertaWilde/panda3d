/**
 * @file test_animEventScheduler.cxx
 * @author panda3d
 * @date 2026-12-10
 */

#include "animEventScheduler.h"

#include "catch_amalgamated.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

// Drains all pending events from the scheduler, in order.
static std::vector<std::string> drain(AnimEventScheduler &sched) {
  std::vector<std::string> result;
  for (;;) {
    std::string name = sched.poll_event();
    if (name.empty()) {
      break;
    }
    result.push_back(name);
  }
  return result;
}

TEST_CASE("AnimEventScheduler fires several events within one frame", "[chan]") {
  AnimEventScheduler sched(1.0);
  REQUIRE(sched.add_event("a", 0.10));
  REQUIRE(sched.add_event("b", 0.20));
  REQUIRE(sched.add_event("c", 0.20)); // same time as b: both must fire
  REQUIRE(sched.add_event("d", 0.25));
  REQUIRE(sched.add_event("e", 0.90));

  // A single large frame step swallows four events at once.
  CHECK(sched.advance_to(0.30) == 4);
  CHECK(drain(sched)
        == std::vector<std::string>({"a", "b", "c", "d"}));

  // The remaining event fires later, exactly once.
  CHECK(sched.advance_to(1.0) == 1);
  CHECK(sched.advance_to(1.0) == 0);
  CHECK(drain(sched) == std::vector<std::string>({"e"}));
}

TEST_CASE("AnimEventScheduler fires events across frames exactly once", "[chan]") {
  AnimEventScheduler sched(1.0);
  const int num_events = 100;
  for (int i = 0; i < num_events; ++i) {
    REQUIRE(sched.add_event("e" + std::to_string(i), (i + 1) / 101.0));
  }

  // Advance in small irregular steps; every event must fire exactly once,
  // in time order.
  std::vector<std::string> fired;
  double t = 0.0;
  int step = 0;
  while (t < 1.0) {
    t = std::min(1.0, t + 0.0037 + 0.004 * (step % 3));
    sched.advance_to(t);
    std::vector<std::string> now = drain(sched);
    fired.insert(fired.end(), now.begin(), now.end());
    ++step;
  }

  REQUIRE(fired.size() == (size_t)num_events);
  for (int i = 0; i < num_events; ++i) {
    CHECK(fired[i] == "e" + std::to_string(i));
  }
}

TEST_CASE("AnimEventScheduler fires an event exactly on the final frame", "[chan]") {
  AnimEventScheduler sched(2.0);
  REQUIRE(sched.add_event("first", 0.0));
  REQUIRE(sched.add_event("last", 2.0));

  // Landing short of the end fires only the t=0 event.
  CHECK(sched.advance_to(1.0) == 1);
  CHECK(drain(sched) == std::vector<std::string>({"first"}));

  // Reaching the final frame fires the end event.
  CHECK(sched.advance_to(2.0) == 1);
  CHECK(drain(sched) == std::vector<std::string>({"last"}));

  // Overshooting is clamped and does not re-fire.
  CHECK(sched.advance_to(2.5) == 0);
  CHECK(sched.get_position() == 2.0);

  // A new play-through re-arms the events.
  sched.reset(0.0);
  CHECK(sched.advance_to(2.0) == 2);
  CHECK(drain(sched) == std::vector<std::string>({"first", "last"}));
}

TEST_CASE("AnimEventScheduler is consistent under non-unit time scale", "[chan]") {
  const double duration = 4.0;
  const double rates[] = {0.25, 1.0, 2.5, 7.3};

  for (double rate : rates) {
    AnimEventScheduler sched(duration);
    const int num_events = 64;
    for (int i = 0; i < num_events; ++i) {
      REQUIRE(sched.add_event("e" + std::to_string(i),
                              duration * (i + 0.5) / num_events));
    }

    // Simulate wall-clock frames at 60 Hz with the given time scale.
    std::vector<std::string> fired;
    double local = 0.0;
    const double wall_dt = 1.0 / 60.0;
    while (local < duration) {
      local = std::min(duration, local + wall_dt * rate);
      sched.advance_to(local);
      std::vector<std::string> now = drain(sched);
      fired.insert(fired.end(), now.begin(), now.end());
    }

    // Whatever the time scale, every event fires exactly once, in order.
    REQUIRE(fired.size() == (size_t)num_events);
    for (int i = 0; i < num_events; ++i) {
      CHECK(fired[i] == "e" + std::to_string(i));
    }
  }
}

TEST_CASE("AnimEventScheduler handles a decreasing playhead", "[chan]") {
  AnimEventScheduler sched(1.0);
  REQUIRE(sched.add_event("a", 0.25));
  REQUIRE(sched.add_event("b", 0.50));
  REQUIRE(sched.add_event("c", 0.75));

  // Play backward from the end: events fire in reverse time order.
  sched.reset(1.0);
  CHECK(sched.advance_to(0.0) == 3);
  CHECK(drain(sched) == std::vector<std::string>({"c", "b", "a"}));

  // Nothing re-fires when sweeping the same range again.
  CHECK(sched.advance_to(1.0) == 0);
  CHECK(sched.advance_to(0.0) == 0);
}

TEST_CASE("AnimEventScheduler rejects invalid input observably", "[chan]") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  AnimEventScheduler sched(1.0);
  REQUIRE(sched.add_event("ok", 0.5));

  // Negative and non-finite durations are rejected and ignored.
  CHECK_FALSE(sched.set_duration(-1.0));
  CHECK_FALSE(sched.set_duration(nan));
  CHECK_FALSE(sched.set_duration(inf));
  CHECK(sched.get_duration() == 1.0);

  // Corrupted animation data: out-of-range and non-finite event times.
  CHECK_FALSE(sched.add_event("", 0.5));
  CHECK_FALSE(sched.add_event("neg", -0.5));
  CHECK_FALSE(sched.add_event("late", 1.5));
  CHECK_FALSE(sched.add_event("nan", nan));
  CHECK_FALSE(sched.add_event("inf", inf));
  CHECK(sched.get_num_events() == 1);
  CHECK(sched.get_num_rejected_events() == 5);

  // NaN progress is rejected and leaves the playhead untouched.
  CHECK(sched.advance_to(nan) == -1);
  CHECK(sched.advance_to(inf) == -1);
  CHECK(sched.get_position() == 0.0);
  CHECK_FALSE(sched.reset(nan));
  CHECK(sched.get_num_invalid_updates() == 6);

  // The scheduler still works afterwards.
  CHECK(sched.advance_to(1.0) == 1);
  CHECK(drain(sched) == std::vector<std::string>({"ok"}));
}

TEST_CASE("AnimEventScheduler enforces a hard cap on the event queue", "[chan]") {
  AnimEventScheduler sched(1.0);
  sched.set_max_pending_events(3);
  for (int i = 0; i < 10; ++i) {
    REQUIRE(sched.add_event("e" + std::to_string(i), (i + 0.5) / 10.0));
  }

  // All ten events fire, but only three are queued.
  CHECK(sched.advance_to(1.0) == 10);
  CHECK(sched.get_num_pending_events() == 3);
  CHECK(sched.get_num_dropped_events() == 7);

  // The first three events are the ones retained.
  CHECK(drain(sched) == std::vector<std::string>({"e0", "e1", "e2"}));
  CHECK(sched.get_num_pending_events() == 0);

  // A zero cap drops everything, without crashing.
  sched.set_max_pending_events(0);
  sched.reset(0.0);
  CHECK(sched.advance_to(1.0) == 10);
  CHECK(sched.get_num_pending_events() == 0);
  CHECK(sched.get_num_dropped_events() == 17);
}

TEST_CASE("AnimEventScheduler delivers events to a handler", "[chan]") {
  AnimEventScheduler sched(1.0);
  REQUIRE(sched.add_event("a", 0.5));
  REQUIRE(sched.add_event("b", 0.75));

  std::vector<std::string> received;
  AnimEventScheduler *sched_ptr = &sched;
  sched.set_event_handler([sched_ptr, &received](const std::string &name) {
    // Calling back into the scheduler from the handler must not deadlock.
    CHECK(sched_ptr->get_position() >= 0.0);
    received.push_back(name);
  });

  CHECK(sched.advance_to(1.0) == 2);
  CHECK(received == std::vector<std::string>({"a", "b"}));
  CHECK(sched.get_num_pending_events() == 0);

  // Clearing the handler reverts to queueing.
  sched.clear_event_handler();
  sched.reset(0.0);
  CHECK(sched.advance_to(1.0) == 2);
  CHECK(sched.get_num_pending_events() == 2);
}

TEST_CASE("AnimEventScheduler handles zero-duration animations", "[chan]") {
  AnimEventScheduler sched(0.0);
  REQUIRE(sched.add_event("only", 0.0));
  CHECK(sched.advance_to(0.0) == 1);
  CHECK(drain(sched) == std::vector<std::string>({"only"}));
  CHECK(sched.advance_to(0.0) == 0);
}

TEST_CASE("AnimEventScheduler is race-free and exactly-once across threads",
          "[chan]") {
  const double duration = 1.0;
  const int num_events = 2000;

  AnimEventScheduler sched(duration);
  sched.set_max_pending_events((size_t)num_events);
  for (int i = 0; i < num_events; ++i) {
    REQUIRE(sched.add_event("e" + std::to_string(i),
                            duration * (i + 0.5) / num_events));
  }

  // Simulate several pipeline stages concurrently advancing the same
  // animation through the same monotonic schedule.  However the presented
  // times interleave, each event must fire exactly once collectively.
  const int num_threads = 4;
  const int steps = 5000;
  std::vector<std::thread> threads;
  threads.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&sched, duration, steps]() {
      for (int s = 1; s <= steps; ++s) {
        sched.advance_to(duration * s / steps);
      }
    });
  }
  for (std::thread &thread : threads) {
    thread.join();
  }

  std::vector<std::string> fired = drain(sched);
  CHECK(sched.get_num_dropped_events() == 0);
  REQUIRE(fired.size() == (size_t)num_events);

  // Every event fired exactly once.
  std::unordered_set<std::string> unique(fired.begin(), fired.end());
  REQUIRE(unique.size() == (size_t)num_events);
  for (int i = 0; i < num_events; ++i) {
    CHECK(unique.count("e" + std::to_string(i)) == 1);
  }
}

TEST_CASE("AnimEventScheduler is safe with concurrent pollers", "[chan]") {
  const int num_events = 4000;
  AnimEventScheduler sched(1.0);
  sched.set_max_pending_events((size_t)num_events);
  for (int i = 0; i < num_events; ++i) {
    REQUIRE(sched.add_event("e" + std::to_string(i), (i + 0.5) / num_events));
  }

  std::atomic<size_t> polled(0);
  std::thread poller([&]() {
    size_t count = 0;
    while (count < (size_t)num_events) {
      if (!sched.poll_event().empty()) {
        ++count;
      } else {
        std::this_thread::yield();
      }
    }
    polled = count;
  });

  std::thread advancer([&]() {
    for (int s = 1; s <= 2000; ++s) {
      sched.advance_to(s / 2000.0);
    }
  });

  advancer.join();
  poller.join();
  CHECK(polled == (size_t)num_events);
  CHECK(sched.get_num_dropped_events() == 0);
}

// The reference implementation that this component replaces: a naive
// per-frame scan over all events.
static size_t naive_advance(const std::vector<std::pair<double, std::string>> &events,
                            double from, double to,
                            std::deque<std::string> &queue, size_t cap) {
  size_t fired = 0;
  for (const auto &event : events) {
    if (event.first >= std::min(from, to) && event.first <= std::max(from, to)) {
      ++fired;
      if (queue.size() < cap) {
        queue.push_back(event.second);
      }
    }
  }
  return fired;
}

TEST_CASE("AnimEventScheduler scheduling overhead vs. naive implementation",
          "[chan]") {
  const double duration = 60.0;
  const int num_events = 2048;
  const int num_frames = 20000;

  std::vector<std::pair<double, std::string>> events;
  events.reserve(num_events);
  for (int i = 0; i < num_events; ++i) {
    events.emplace_back(duration * (i + 0.5) / num_events,
                        "e" + std::to_string(i));
  }

  // Time the naive full-scan implementation.
  size_t naive_total = 0;
  std::deque<std::string> naive_queue;
  auto begin = std::chrono::steady_clock::now();
  {
    double t = 0.0;
    for (int f = 0; f < num_frames; ++f) {
      double next = duration * (f + 1) / num_frames;
      naive_total += naive_advance(events, t, next, naive_queue, 4096);
      naive_queue.clear();
      t = next;
    }
  }
  auto naive_time = std::chrono::steady_clock::now() - begin;

  // Time the scheduler on the identical workload.
  size_t sched_total = 0;
  AnimEventScheduler sched(duration);
  sched.set_max_pending_events(4096);
  for (const auto &event : events) {
    REQUIRE(sched.add_event(event.second, event.first));
  }
  begin = std::chrono::steady_clock::now();
  {
    for (int f = 0; f < num_frames; ++f) {
      sched_total += (size_t)sched.advance_to(duration * (f + 1) / num_frames);
      sched.clear_pending_events();
    }
  }
  auto sched_time = std::chrono::steady_clock::now() - begin;

  // Both must have fired every event exactly once.
  REQUIRE(naive_total == (size_t)num_events);
  REQUIRE(sched_total == (size_t)num_events);

  // The scheduling overhead must not exceed 1.05x the naive implementation.
  auto naive_ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(naive_time).count();
  auto sched_ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(sched_time).count();
  CHECK(sched_ns <= (int64_t)(naive_ns * 1.05));
}
