#!/usr/bin/env python3
"""Standalone acceptance tests for direct.showutil.ClickHitArbiter.

This file deliberately imports the source tree directly so it can run without
a built Panda3D installation:

    python3 tests/showutil/test_click_hit_arbiter.py -v
"""

import sys
import threading
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "direct" / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from showutil.ClickHitArbiter import (  # noqa: E402
    DEFAULT_VIEWPORT,
    PandaClickGate,
    ClickHitArbiter,
    REASON_DISPOSED,
    arbitrate_hits,
    build_scene_click_guard,
    make_surface,
    surfaces_from_mouse_watcher,
)


CENTER_FRAME = (-0.1, 0.1, -0.1, 0.1)
BUTTON_FRAME = (-0.2, 0.2, -0.2, 0.2)
FULL_FRAME = (-1.0, 1.0, -1.0, 1.0)


def button(surface_id, order, *, frame=BUTTON_FRAME, alpha=1.0, sequence=0, active=True):
    return make_surface(
        surface_id,
        frame,
        order=order,
        sequence=sequence,
        alpha=alpha,
        active=active,
    )


class FakeRegion:
    def __init__(self, name, frame, sort=0, active=True):
        self._name = name
        self._frame = frame
        self._sort = sort
        self._active = active

    def get_name(self):
        return self._name

    def getName(self):
        return self._name

    def get_frame(self):
        return self._frame

    def getFrame(self):
        return self._frame

    def get_sort(self):
        return self._sort

    def getSort(self):
        return self._sort

    def get_active(self):
        return self._active

    def getActive(self):
        return self._active


class FakeGroup:
    def __init__(self, regions):
        self._regions = regions

    def get_num_regions(self):
        return len(self._regions)

    def get_region(self, index):
        return self._regions[index]


class FakeWatcher:
    def __init__(self, regions, groups=(), mouse=(0.0, 0.0)):
        self._regions = regions
        self._groups = groups
        self._mouse = mouse

    def get_num_regions(self):
        return len(self._regions)

    def get_region(self, index):
        return self._regions[index]

    def get_num_groups(self):
        return len(self._groups)

    def get_group(self, index):
        return self._groups[index]

    def get_mouse(self):
        return self._mouse


class FakeBase:
    def __init__(self):
        self.handlers = {}

    def accept(self, event, handler):
        self.handlers[event] = handler


class DestructibleWidget:
    def __init__(self):
        self.destroyed = False
        self.empty = False

    def is_alive(self):
        return not self.destroyed

    def isEmpty(self):
        return self.empty or self.destroyed

    def destroy(self):
        self.destroyed = True
        self.empty = True


class LayoutTests(unittest.TestCase):
    def test_single_layer_button_wins_but_scene_remains_reachable(self):
        scene = button("photo-scene", -100, frame=FULL_FRAME, sequence=0)
        camera_button = button("camera-button", 10, sequence=1)
        arbiter = ClickHitArbiter()

        hit = arbiter.resolve([scene, camera_button], 0.0, 0.0)
        self.assertTrue(hit.accepted)
        self.assertEqual(hit.hit_id, "camera-button")
        self.assertEqual(hit.order, 10)

        outside_button = arbiter.resolve([scene, camera_button], 0.9, 0.9)
        self.assertTrue(outside_button.accepted)
        self.assertEqual(outside_button.hit_id, "photo-scene")

        calls = []
        result = arbiter.dispatch(
            [scene, camera_button],
            0.0,
            0.0,
            on_hit=lambda decision, target: calls.append(decision.hit_id),
        )
        self.assertTrue(result.delivered)
        self.assertEqual(calls, ["camera-button"])

    def test_ten_stacked_layers_match_visual_order(self):
        layers = [button(f"layer-{index}", index, frame=CENTER_FRAME, sequence=index) for index in range(10)]
        scene = button("photo-scene", -100, frame=FULL_FRAME)
        candidates = [scene] + list(reversed(layers))
        arbiter = ClickHitArbiter()

        for x, y in ((0.0, 0.0), (-0.09, -0.09), (0.09, 0.09)):
            decision = arbiter.resolve(candidates, x, y)
            self.assertTrue(decision.accepted, (x, y, decision.reason))
            self.assertEqual(decision.hit_id, "layer-9")
            self.assertEqual(decision.order, 9)

        calls = []
        result = arbiter.dispatch(
            candidates,
            0.0,
            0.0,
            on_hit=lambda decision, target: calls.append(decision.hit_id),
        )
        self.assertEqual(calls, ["layer-9"])
        self.assertEqual(arbiter.stats.hits, 1)

    def test_semi_transparent_top_button_does_not_pass_through(self):
        scene = button("photo-scene", -100, frame=FULL_FRAME)
        lower = button("lower-panel", 5, frame=CENTER_FRAME, alpha=1.0)
        for alpha in (0.1, 0.25, 0.5, 0.75, 0.9):
            top = button("semi-transparent-button", 9, frame=CENTER_FRAME, alpha=alpha)
            with self.subTest(alpha=alpha):
                decision = arbitrate_hits([scene, lower, top], 0.0, 0.0)
                self.assertTrue(decision.accepted)
                self.assertEqual(decision.hit_id, "semi-transparent-button")
                self.assertEqual(decision.target.alpha, alpha)

    def test_explicit_order_beats_registration_and_alpha(self):
        first_registered_top_by_list = button("listed-first", 1, alpha=0.99, sequence=0)
        later_high_order = button("listed-later", 100, alpha=0.01, sequence=1)
        decision = arbitrate_hits(
            [first_registered_top_by_list, later_high_order],
            0.0,
            0.0,
        )
        self.assertEqual(decision.hit_id, "listed-later")


class InvalidInputTests(unittest.TestCase):
    def setUp(self):
        self.surface = button("valid", 1, frame=CENTER_FRAME)

    def test_out_of_bounds_and_non_finite_coordinates_are_rejected(self):
        arbiter = ClickHitArbiter()
        bad_points = [
            (2.0, 0.0),
            (-2.0, 0.0),
            (0.0, 2.0),
            (0.0, -2.0),
            (1.0001, 0.0),
            (float("nan"), 0.0),
            (0.0, float("nan")),
            (float("inf"), 0.0),
            (0.0, float("-inf")),
            ("not-a-number", 0.0),
            (None, 0.0),
        ]
        for x, y in bad_points:
            with self.subTest(x=x, y=y):
                decision = arbiter.resolve([self.surface], x, y)
                self.assertFalse(decision.accepted)
                self.assertIn(decision.reason, ("invalid-coordinate", "out-of-bounds"))

    def test_pixel_viewport_is_supported(self):
        pixel_button = make_surface(
            "pixel-button",
            (900.0, 1020.0, 500.0, 580.0),
            order=1,
        )
        arbiter = ClickHitArbiter(viewport=(0.0, 1920.0, 0.0, 1080.0))

        hit = arbiter.resolve([pixel_button], 960.0, 540.0)
        self.assertEqual(hit.hit_id, "pixel-button")

        outside = arbiter.resolve([pixel_button], 1921.0, 540.0)
        self.assertEqual(outside.reason, "out-of-bounds")

    def test_huge_order_and_depth_do_not_recurse_or_crash(self):
        huge = make_surface(
            "huge-hierarchy",
            CENTER_FRAME,
            order=10**100,
            depth=10**100,
        )
        decision = arbitrate_hits([huge], 0.0, 0.0)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.hit_id, "huge-hierarchy")
        self.assertEqual(decision.order, 10**100)

    def test_invalid_frames_are_observable_rejections(self):
        invalid_candidates = [
            {"id": "none-frame", "frame": None},
            {"id": "short-frame", "frame": (0.0, 1.0, 0.0)},
            {"id": "nan-frame", "frame": (0.0, 1.0, float("nan"), 1.0)},
            {"id": "inverted-frame", "frame": (1.0, 0.0, 0.0, 1.0)},
            object(),
        ]
        for candidate in invalid_candidates:
            decision = arbitrate_hits([candidate], 0.0, 0.0)
            self.assertFalse(decision.accepted)

        decision = arbitrate_hits(invalid_candidates, 0.0, 0.0)
        self.assertEqual(decision.reason, "invalid-frame")
        self.assertGreaterEqual(decision.details["invalid_candidates"], 4)

    def test_invalid_viewport_and_candidate_iterable_are_safe(self):
        decision = arbitrate_hits([self.surface], 0.0, 0.0, viewport=("bad",))
        self.assertEqual(decision.reason, "invalid-viewport")

        decision = arbitrate_hits(None, 0.0, 0.0)
        self.assertEqual(decision.reason, "invalid-candidates")


class DispatchLifecycleTests(unittest.TestCase):
    def test_destroyed_target_is_rejected_before_callback(self):
        widget = DestructibleWidget()
        surface = make_surface(
            "doomed",
            CENTER_FRAME,
            order=1,
            is_alive=widget.is_alive,
        )
        widget.destroy()
        arbiter = ClickHitArbiter()
        calls = []
        result = arbiter.dispatch(
            [surface],
            0.0,
            0.0,
            on_hit=lambda decision, target: calls.append(decision),
        )
        self.assertFalse(result.delivered)
        self.assertEqual(result.decision.reason, "target-destroyed")
        self.assertEqual(calls, [])
        self.assertEqual(arbiter.stats.destroyed_rejections, 1)
        self.assertIsNotNone(arbiter.last_rejection)

    def test_destruction_inside_callback_does_not_crash_or_reinvoke(self):
        widget = DestructibleWidget()
        surface = make_surface("self-destroying", CENTER_FRAME, order=1, is_alive=widget.is_alive)
        calls = []

        def handle(decision, target):
            calls.append(decision.hit_id)
            widget.destroy()

        arbiter = ClickHitArbiter()
        result = arbiter.dispatch([surface], 0.0, 0.0, on_hit=handle)
        self.assertTrue(result.delivered)
        self.assertEqual(calls, ["self-destroying"])
        self.assertTrue(widget.destroyed)

    def test_callback_errors_are_contained_and_observable(self):
        arbiter = ClickHitArbiter()

        def bad_callback(decision, target):
            raise RuntimeError("photo task exploded")

        result = arbiter.dispatch([button("ok", 1)], 0.0, 0.0, on_hit=bad_callback)
        self.assertFalse(result.delivered)
        self.assertIn("RuntimeError", result.error)
        self.assertIn("photo task exploded", result.error)
        self.assertEqual(arbiter.stats.callback_errors, 1)
        self.assertEqual(arbiter.last_rejection.reason, "callback-error")

        recovery = arbiter.dispatch(
            [button("ok", 1)],
            0.0,
            0.0,
            on_hit=lambda decision, target: None,
        )
        self.assertTrue(recovery.delivered)

        strict = ClickHitArbiter(strict_callbacks=True)
        with self.assertRaises(RuntimeError):
            strict.dispatch([button("ok", 1)], 0.0, 0.0, on_hit=bad_callback)

    def test_click_id_deduplicates_duplicate_dispatch(self):
        arbiter = ClickHitArbiter(dedupe_capacity=16)
        calls = []
        handler = lambda decision, target: calls.append(decision.hit_id)
        first = arbiter.dispatch([button("once", 1)], 0.0, 0.0, on_hit=handler, click_id="click-42")
        second = arbiter.dispatch([button("once", 1)], 0.0, 0.0, on_hit=handler, click_id="click-42")
        third = arbiter.dispatch([button("once", 1)], 0.0, 0.0, on_hit=handler, click_id="click-43")

        self.assertTrue(first.delivered)
        self.assertTrue(second.duplicate)
        self.assertFalse(second.delivered)
        self.assertTrue(third.delivered)
        self.assertEqual(calls, ["once", "once"])
        self.assertEqual(arbiter.stats.duplicates, 1)

    def test_auxiliary_indexes_have_fixed_capacity(self):
        arbiter = ClickHitArbiter(dedupe_capacity=8, rejection_history=8)
        handler = lambda decision, target: None
        for click_id in range(100):
            arbiter.dispatch([button("b", 1)], 0.0, 0.0, on_hit=handler, click_id=click_id)
        self.assertLessEqual(len(arbiter._seen_clicks), 8)

        for index in range(50):
            arbiter.dispatch([button("b", 1)], 2.0 + index * 0.001, 0.0)
        self.assertLessEqual(len(arbiter.recent_rejections), 8)
        self.assertEqual(arbiter.stats.rejections, 50)

    def test_streaming_generators_and_hierarchy_memory_are_bounded(self):
        arbiter = ClickHitArbiter(rejection_history=4)

        def surfaces():
            for index in range(10_000):
                yield button(f"surface-{index}", index, frame=FULL_FRAME, sequence=index)

        decision = arbiter.resolve(surfaces(), 0.0, 0.0)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.hit_id, "surface-9999")
        self.assertFalse(hasattr(arbiter, "_surfaces"))
        self.assertFalse(hasattr(arbiter, "_hierarchy_index"))

        for index in range(20):
            arbiter.resolve([button("outside", 1)], 2.0 + index, 0.0)
        self.assertLessEqual(len(arbiter.recent_rejections), 4)

    def test_rejection_listener_is_isolated_from_listener_errors(self):
        observed = []

        def listener(decision):
            observed.append(decision.reason)
            raise RuntimeError("observer failure")

        arbiter = ClickHitArbiter(rejection_listener=listener)
        result = arbiter.dispatch([button("b", 1)], float("nan"), 0.0)
        self.assertFalse(result.delivered)
        self.assertEqual(observed, ["invalid-coordinate"])
        self.assertEqual(arbiter.stats.listener_errors, 1)

    def test_arbiter_disposed_inside_callback_finishes_current_dispatch(self):
        arbiter = ClickHitArbiter()

        def dispose_during_callback(decision, target):
            arbiter.dispose()

        result = arbiter.dispatch(
            [button("self-disposing-gate", 1)],
            0.0,
            0.0,
            on_hit=dispose_during_callback,
        )
        self.assertTrue(result.delivered)
        self.assertTrue(arbiter._disposed)

        after_dispose = arbiter.dispatch([button("later", 1)], 0.0, 0.0)
        self.assertFalse(after_dispose.delivered)
        self.assertEqual(after_dispose.decision.reason, REASON_DISPOSED)


class StressTests(unittest.TestCase):
    def test_ten_thousand_clicks_with_ui_toggling_have_one_trigger_each(self):
        layers = [button(f"layer-{index}", index, frame=CENTER_FRAME, sequence=index) for index in range(10)]
        arbiter = ClickHitArbiter(dedupe_capacity=512)
        calls = []
        call_lock = threading.Lock()

        def on_hit(decision, target):
            with call_lock:
                calls.append(decision.hit_id)

        top_layer_active = True
        for click_index in range(10_000):
            if click_index % 200 == 0:
                top_layer_active = not top_layer_active
            snapshot = tuple(
                layers[index]._replace(active=(top_layer_active if index == 9 else True))
                for index in range(10)
            )
            result = arbiter.dispatch(
                snapshot,
                0.0,
                0.0,
                on_hit=on_hit,
                click_id=click_index,
            )
            self.assertTrue(result.delivered, (click_index, result.error, result.decision.reason))
            expected_top = 9 if top_layer_active else 8
            self.assertEqual(result.decision.hit_id, f"layer-{expected_top}")

        self.assertEqual(len(calls), 10_000)
        self.assertEqual(arbiter.stats.callback_errors, 0)
        self.assertEqual(arbiter.stats.duplicates, 0)

    def test_concurrent_clicks_and_toggles_have_no_lost_or_double_calls(self):
        base_layers = [button(f"layer-{index}", index, frame=CENTER_FRAME, sequence=index) for index in range(10)]
        state = {"snapshot": tuple(base_layers)}
        snapshot_lock = threading.Lock()
        calls = []
        calls_lock = threading.Lock()
        errors = []
        arbiter = ClickHitArbiter(dedupe_capacity=64)

        def current_snapshot():
            with snapshot_lock:
                return state["snapshot"]

        def record_hit(decision, target):
            with calls_lock:
                calls.append(decision.hit_id)

        def worker():
            try:
                for _ in range(1_250):
                    result = arbiter.dispatch(current_snapshot(), 0.0, 0.0, on_hit=record_hit)
                    if not result.delivered:
                        errors.append((result.decision.reason, result.error))
            except Exception as exc:  # pragma: no cover - stress failure diagnostic
                errors.append(repr(exc))

        def toggler():
            top_active = True
            for _ in range(1_000):
                top_active = not top_active
                with snapshot_lock:
                    state["snapshot"] = tuple(
                        base_layers[index]._replace(active=(top_active if index == 9 else True))
                        for index in range(10)
                    )

        workers = [threading.Thread(target=worker) for _ in range(8)]
        toggle_thread = threading.Thread(target=toggler)
        for thread in workers:
            thread.start()
        toggle_thread.start()
        toggle_thread.join(timeout=30)
        for thread in workers:
            thread.join(timeout=30)

        self.assertFalse(toggle_thread.is_alive())
        self.assertFalse(any(thread.is_alive() for thread in workers))
        self.assertEqual(errors, [])
        self.assertEqual(len(calls), 10_000)


class PandaAdapterTests(unittest.TestCase):
    def test_mouse_watcher_regions_become_ordered_surfaces(self):
        watcher = FakeWatcher([
            FakeRegion("PGMouseWatcherBackground", (0.0, 0.0, 0.0, 0.0), 0, False),
            FakeRegion("lower-panel", FULL_FRAME, 100),
            FakeRegion("camera-button", BUTTON_FRAME, 32768 + 10),
        ], groups=[FakeGroup([FakeRegion("group-button", CENTER_FRAME, 999)])])

        surfaces = surfaces_from_mouse_watcher(watcher)
        ids = {surface.id for surface in surfaces}
        self.assertNotIn("PGMouseWatcherBackground", ids)
        self.assertIn("camera-button", ids)
        self.assertIn("group-button", ids)

        gate = PandaClickGate(watcher)
        result = gate.consume(0.0, 0.0)
        self.assertTrue(result.delivered is False or result.decision.accepted)
        self.assertEqual(result.decision.hit_id, "camera-button")
        self.assertEqual(result.decision.order, 32778)

    def test_scene_guard_skips_scene_callback_for_ui_and_falls_back_outside(self):
        ui_watcher = FakeWatcher([FakeRegion("camera-button", BUTTON_FRAME, 10)])
        base = FakeBase()
        scene_calls = []
        guard, gate = build_scene_click_guard(
            base,
            lambda: scene_calls.append("photo"),
            gate=PandaClickGate(ui_watcher),
        )
        self.assertIn("mouse1", base.handlers)
        base.handlers["mouse1"]()
        self.assertEqual(scene_calls, [])

        outside_watcher = FakeWatcher([FakeRegion("camera-button", BUTTON_FRAME, 10)], mouse=(0.9, 0.9))
        outside_base = FakeBase()
        outside_calls = []
        outside_guard, outside_gate = build_scene_click_guard(
            outside_base,
            lambda: outside_calls.append("photo"),
            gate=PandaClickGate(outside_watcher),
        )
        outside_base.handlers["mouse1"]()
        self.assertEqual(outside_calls, ["photo"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
