"""Acceptance tests for the combined camera collision/zoom/view rig.

The tests use the engine-free camera core so they run in source-only
checkouts.  Panda3D integration coverage lives in
``test_camera_collision_panda.py``.
"""

import math
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.CameraCollisionMath import (  # noqa: E402
    CameraDistanceTable,
    CameraRigCore,
    DistanceTableRow,
    PenetrationLog,
    evaluate_bodies,
    orbit_direction,
    resolve_raw_distance,
    smooth_distance,
    sphere_sphere_clearance,
    wrap_angle,
)


def wall_ring(count=8, radius=5.0, body_radius=1.2):
    return [
        ((radius * math.sin(2.0 * math.pi * index / count),
          radius * math.cos(2.0 * math.pi * index / count), 0.0),
         body_radius, f"wall-{index}")
        for index in range(count)
    ]


class CollisionBoundaryTests(unittest.TestCase):
    def assert_clear_of_bodies(self, camera_pos, bodies, radius, skin=0.05):
        for center, body_radius, name in bodies:
            gap = sphere_sphere_clearance(
                camera_pos, radius, center, body_radius)
            self.assertGreaterEqual(
                gap, -skin - 1e-7,
                f"camera overlaps {name}: gap={gap}")

    def test_flush_surface_stays_out_on_first_frame(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=8.0,
                            camera_radius=0.35, skin=0.05)
        bodies = [((0.0, 8.35, 0.0), 0.35, "flush-wall")]
        result = rig.update(1.0 / 60.0, bodies)
        self.assertTrue(result.penetrated)
        self.assertLess(result.actual_distance, 8.0 - 0.04)
        self.assert_clear_of_bodies(result.camera_pos, bodies, 0.35)

    def test_target_inside_body_degrades_to_minimum(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=8.0,
                            min_distance=0.5)
        result = rig.update(
            1.0 / 60.0, [((0.1, 0.0, 0.0), 1.0, "enclosing")])
        self.assertTrue(result.target_inside)
        self.assertTrue(result.penetrated)
        self.assertEqual(result.actual_distance, 0.5)
        self.assertEqual(result.hit_body, "enclosing")

    def test_overlapping_bodies_choose_nearest(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=8.0)
        result = rig.update(1.0 / 60.0, [
            ((0.0, 6.0, 0.0), 1.0, "far-wall"),
            ((0.0, 4.5, 0.0), 1.0, "near-wall"),
        ])
        self.assertEqual(result.hit_body, "near-wall")
        self.assertAlmostEqual(result.raw_allowed_distance, 3.1, places=6)

    def test_sphere_probe_catches_glancing_geometry(self):
        target = (0.0, 0.0, 0.0)
        view = (0.0, 1.0, 0.0)
        body = ((0.45, 8.0, 0.0), 0.3, "pillar")
        hits = evaluate_bodies(
            target, view, 8.0, 0.35, [body], [])
        self.assertTrue(hits)
        allowed, _ray, sphere, name, penetrated = resolve_raw_distance(
            8.0, hits, False, 0.5, 0.05)
        self.assertLess(allowed, 8.0)
        self.assertIsNotNone(sphere)
        self.assertEqual(name, "pillar")
        self.assertTrue(penetrated)

    def test_fast_rotation_and_zoom_never_penetrate(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=8.0,
                            camera_radius=0.35, skin=0.05)
        bodies = wall_ring()
        for frame in range(1, 1500):
            if frame % 2:
                rig.rotate(179.0, 35.0 if frame % 4 == 1 else -70.0)
            else:
                rig.rotate(-179.0, 0.0)
            rig.zoom(6.0 if frame % 3 == 0 else -4.0)
            result = rig.update(1.0 / 60.0, bodies)
            self.assert_clear_of_bodies(
                result.camera_pos, bodies, 0.35)
            self.assertEqual(result.frame, frame)


class ZoomTests(unittest.TestCase):
    def test_zoom_out_is_damped_and_zoom_in_is_immediate(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=4.0,
                            zoom_out_time=0.15)
        rig.set_requested_distance(12.0)
        result = rig.update(1.0 / 60.0, [])
        self.assertGreater(result.actual_distance, 4.0)
        self.assertLess(result.actual_distance, 12.0)

        rig.set_requested_distance(2.0)
        result = rig.update(1.0 / 60.0, [])
        self.assertEqual(result.actual_distance, 2.0)

    def test_zoom_out_does_not_overshoot(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=1.0,
                            max_distance=20.0)
        rig.set_requested_distance(20.0)
        previous = rig.actual_distance
        for _ in range(180):
            result = rig.update(1.0 / 60.0, [])
            self.assertGreaterEqual(result.actual_distance, previous)
            self.assertLessEqual(result.actual_distance, 20.0)
            previous = result.actual_distance
        self.assertAlmostEqual(previous, 20.0, places=3)

    def test_smooth_distance_deadband_removes_micro_jitter(self):
        value = 5.0
        for _ in range(100):
            value = smooth_distance(value, 5.0000001, 1.0 / 60.0)
        self.assertEqual(value, 5.0000001)


class ViewTransitionTests(unittest.TestCase):
    def test_switch_uses_shortest_path_and_lands_exactly(self):
        rig = CameraRigCore(yaw=170.0, pitch=5.0, distance=6.0)
        self.assertTrue(rig.switch_view(-170.0, 25.0, duration=0.2))
        angles = []
        for _ in range(20):
            result = rig.update(1.0 / 60.0, [])
            angles.append(result.yaw)
        self.assertLessEqual(max(angles), 180.0)
        self.assertGreaterEqual(min(angles), -180.0)
        self.assertEqual(rig.yaw, -170.0)
        self.assertEqual(rig.pitch, 25.0)
        self.assertFalse(rig.transitioning)
        self.assertLessEqual(
            max(abs(wrap_angle(b - a))
                for a, b in zip(angles, angles[1:])), 10.0)

    def test_rotation_during_switch_continues_from_current_sample(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=6.0)
        rig.switch_view(90.0, 0.0, duration=0.4)
        for _ in range(5):
            rig.update(1.0 / 60.0, [])
        before = rig.yaw
        rig.rotate(5.0)
        self.assertAlmostEqual(rig.yaw, wrap_angle(before + 5.0))
        self.assertFalse(rig.transitioning)


class InvalidInputTests(unittest.TestCase):
    def test_bad_dt_and_zoom_are_ignored_without_corrupting_state(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=6.0)
        rig.update(1.0 / 60.0, [])
        before = (rig.yaw, rig.pitch, rig.requested_distance,
                  rig.actual_distance)
        result = rig.update(float("nan"), [])
        self.assertTrue(result.degraded)
        self.assertTrue(math.isfinite(result.actual_distance))
        self.assertFalse(rig.zoom(float("nan")))
        self.assertFalse(rig.rotate(float("inf"), float("nan")))
        after = (rig.yaw, rig.pitch, rig.requested_distance,
                 rig.actual_distance)
        for old, new in zip(before, after):
            self.assertAlmostEqual(old, new, places=6)

    def test_malformed_bodies_are_skipped(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=8.0)
        result = rig.update(1.0 / 60.0, [
            ((float("nan"), 0.0, 0.0), 1.0, "bad-position"),
            ((0.0, 5.0, 0.0), float("inf"), "bad-radius"),
            ((0.0, 6.0, 0.0), 1.0, "good-wall"),
        ])
        self.assertEqual(result.hit_body, "good-wall")
        self.assertTrue(math.isfinite(result.actual_distance))

    def test_zero_view_falls_back_to_stable_axis(self):
        side = orbit_direction(0.0, 90.0)
        self.assertAlmostEqual(sum(value * value for value in side), 1.0)
        hits = evaluate_bodies(
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 8.0, 0.35,
            [((0.0, 5.0, 0.0), 1.0, "wall")], [])
        self.assertTrue(hits)

    def test_extreme_zoom_is_clamped(self):
        rig = CameraRigCore(yaw=0.0, pitch=0.0, distance=6.0,
                            min_distance=0.5, max_distance=20.0)
        rig.set_requested_distance(float("inf"))
        self.assertLessEqual(rig.requested_distance, 20.0)
        rig.set_requested_distance(-1e300)
        self.assertGreaterEqual(rig.requested_distance, 0.5)


class TableAndLogTests(unittest.TestCase):
    def test_table_is_updated_every_frame_and_bounded(self):
        table = CameraDistanceTable(capacity=4)
        for frame in range(1, 11):
            table.add_row(DistanceTableRow(
                frame=frame, time=frame / 60.0,
                camera_pos=(0, 1, 0), target_pos=(0, 0, 0),
                requested_distance=8.0, ray_hit_body=None,
                sphere_hit_body=None, hit_body=None,
                raw_allowed_distance=8.0, actual_distance=8.0,
                penetrated=False))
        self.assertEqual(len(table.rows), 4)
        self.assertEqual(table.latest.frame, 10)
        self.assertIn("actual", table.format_text())

    def test_penetration_episode_spans_contiguous_frames(self):
        log = PenetrationLog()
        for frame in range(1, 6):
            log.update(frame, frame / 60.0, "wall", 8.0, 4.0)
        log.update(6, 6 / 60.0, None, 8.0, 8.0)
        self.assertEqual(len(log.events), 1)
        event = log.events[0]
        self.assertEqual(event.frames, 5)
        self.assertEqual(event.end_frame, 6)


class LongRunStabilityTests(unittest.TestCase):
    def test_one_hour_of_combined_input_stays_finite_and_bounded(self):
        """Simulate 60 Hz for one hour without allocating unbounded history."""
        frames = 60 * 60 * 60
        rig = CameraRigCore(
            yaw=0.0, pitch=0.0, distance=8.0,
            camera_radius=0.35, min_distance=0.5, max_distance=30.0,
            table_capacity=240, log_capacity=64)
        bodies = wall_ring()

        for frame in range(1, frames + 1):
            if frame % 2 == 0:
                rig.rotate(7.0, 0.4 if frame % 3 else -0.8)
            if frame % 17 == 0:
                rig.zoom(1.0 if (frame // 17) % 2 else -1.0)
            result = rig.update(1.0 / 60.0, bodies)
            if frame % 5000 == 0:
                self.assertTrue(math.isfinite(result.actual_distance))
                self.assertGreaterEqual(
                    result.actual_distance, rig.min_distance)

        # Leave the camera on a clear, fixed view and verify that the long
        # session has not produced drift or a limit cycle.
        rig.set_requested_distance(8.0)
        final_distances = []
        for frame in range(1200):
            result = rig.update(1.0 / 60.0, [])
            final_distances.append(result.actual_distance)
        self.assertLessEqual(len(rig.table.rows), 240)
        self.assertLessEqual(len(rig.log.events), 64)
        tail = final_distances[-600:]
        self.assertLess(max(tail) - min(tail), 1e-9)
        self.assertAlmostEqual(tail[-1], 8.0, places=6)

    def test_combined_dynamic_operation_stays_outside_geometry(self):
        rig = CameraRigCore(
            yaw=0.0, pitch=0.0, distance=8.0,
            camera_radius=0.35, min_distance=0.5)
        bodies = wall_ring()
        for frame in range(1, 10001):
            rig.rotate(13.0 if frame % 20 else -260.0,
                       2.0 if frame % 2 else -4.0)
            if frame % 11 == 0:
                rig.zoom(3.0)
            elif frame % 23 == 0:
                rig.zoom(-3.0)
            result = rig.update(1.0 / 60.0, bodies)
            for center, radius, name in bodies:
                gap = sphere_sphere_clearance(
                    result.camera_pos, 0.35, center, radius)
                self.assertGreaterEqual(
                    gap, -0.0500001,
                    f"frame {frame} overlaps {name}: {gap}")


class PerformanceTests(unittest.TestCase):
    def test_thousand_frame_detection_stays_under_one_ms_per_frame(self):
        frames = 1000
        bodies = wall_ring()
        rig = CameraRigCore(
            yaw=0.0, pitch=0.0, distance=8.0,
            table_capacity=frames, log_capacity=frames)

        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            for frame in range(frames):
                rig.rotate(4.0, 0.2)
                rig.update(1.0 / 60.0, bodies)
            best = min(best, time.perf_counter() - start)

        per_frame_ms = best * 1000.0 / frames
        print(f"\ncamera update: {per_frame_ms:.4f} ms/frame "
              f"({best * 1000.0:.3f} ms / {frames} frames)")
        self.assertLess(per_frame_ms, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
