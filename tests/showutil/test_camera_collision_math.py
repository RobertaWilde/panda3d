""" Unit tests for the Panda3D-free camera collision math core.

These tests run with plain ``python -m unittest`` as well as pytest and need
no graphics context: collision bodies are modeled analytically as spheres
(the same primitive Panda3D's CollisionSphere exposes), which is enough to
exercise every branch of the avoidance state machine.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.CameraCollisionMath import (  # noqa: E402
    PROBE_RAY,
    PROBE_SPHERE,
    CameraDistanceTable,
    CollisionHit,
    DistanceTableRow,
    PenetrationLog,
    camera_position_for_distance,
    evaluate_bodies,
    ray_sphere_hit,
    resolve_raw_distance,
    sphere_axis_constraint,
    smooth_distance,
    sphere_sphere_clearance,
)

ORIGIN = (0.0, 0.0, 0.0)
VIEW_Y = (0.0, 1.0, 0.0)


def make_sphere_body(name, center, radius):
    return {"name": name, "center": tuple(center), "radius": float(radius)}


def probe_bodies(bodies, target=ORIGIN, view=VIEW_Y, requested=8.0,
                 camera_radius=0.35):
    """ Reproduce the ray + sphere probes against analytic sphere bodies.

    Returns the exact list of :class:`CollisionHit` objects the Panda3D
    traverser would hand to ``resolve_raw_distance`` for one frame.
    """
    hits = []
    camera_center = camera_position_for_distance(target, view, requested)
    for body in bodies:
        ray_t = ray_sphere_hit(target, view, body["center"], body["radius"])
        if ray_t is not None and ray_t <= requested:
            hits.append(CollisionHit(PROBE_RAY, body["name"], ray_t))

        constrained = sphere_axis_constraint(
            target, view, requested, camera_radius,
            body["center"], body["radius"])
        if constrained is not None:
            hits.append(CollisionHit(
                PROBE_SPHERE, body["name"], constrained))
    return hits


class RaySphereTests(unittest.TestCase):
    def test_miss_returns_none(self):
        self.assertIsNone(
            ray_sphere_hit(ORIGIN, VIEW_Y, (5.0, 0.0, 0.0), 1.0))

    def test_head_on_hit_distance(self):
        hit = ray_sphere_hit(ORIGIN, VIEW_Y, (0.0, 5.0, 0.0), 1.0)
        self.assertAlmostEqual(hit, 4.0, places=6)

    def test_origin_inside_returns_zero(self):
        hit = ray_sphere_hit(ORIGIN, VIEW_Y, (0.0, 0.2, 0.0), 1.0)
        self.assertEqual(hit, 0.0)

    def test_hit_behind_origin_ignored(self):
        self.assertIsNone(
            ray_sphere_hit(ORIGIN, VIEW_Y, (0.0, -5.0, 0.0), 1.0))


class ResolveDistanceTests(unittest.TestCase):
    def test_no_hits_keeps_requested_distance(self):
        allowed, ray_hit, sphere_hit, body, penetrated = resolve_raw_distance(
            8.0, [], False, 0.5, 0.05)
        self.assertEqual(allowed, 8.0)
        self.assertIsNone(ray_hit)
        self.assertIsNone(sphere_hit)
        self.assertIsNone(body)
        self.assertFalse(penetrated)

    def test_ray_hit_shrinks_distance_with_skin(self):
        # Boundary 1: wall exactly where the camera wants to be.
        bodies = [make_sphere_body("wall", (0.0, 6.0, 0.0), 1.0)]
        hits = probe_bodies(bodies)
        allowed, _, _, body, penetrated = resolve_raw_distance(
            8.0, hits, False, 0.5, 0.05)
        # Near side of the wall is at t=5; the sphere probe then subtracts
        # the 0.35 camera radius and the 0.05 skin -> 4.60.
        self.assertAlmostEqual(allowed, 4.60, places=6)
        self.assertEqual(body, "wall")
        self.assertTrue(penetrated)

    def test_camera_pressed_flat_against_surface(self):
        # Boundary 1 (explicit): the requested camera point sits exactly on
        # the wall surface.  The skin must still pull it out of the wall.
        bodies = [make_sphere_body("wall", (0.0, 8.35, 0.0), 0.35)]
        hits = probe_bodies(bodies, requested=8.0, camera_radius=0.35)
        allowed, *_ = resolve_raw_distance(8.0, hits, False, 0.5, 0.05)
        self.assertLess(allowed, 8.0)
        # The resolved camera sphere must sit fully outside the body.
        camera_center = camera_position_for_distance(ORIGIN, VIEW_Y, allowed)
        gap = sphere_sphere_clearance(camera_center, 0.35,
                                      (0.0, 8.35, 0.0), 0.35)
        self.assertGreaterEqual(gap, -0.06)

    def test_target_inside_wall_collapses_to_minimum(self):
        # Boundary 2: target embedded in geometry.
        bodies = [make_sphere_body("wall", (0.0, 0.1, 0.0), 1.0)]
        hits = probe_bodies(bodies)
        allowed, _, _, body, penetrated = resolve_raw_distance(
            8.0, hits, True, 0.5, 0.05)
        self.assertEqual(allowed, 0.5)
        self.assertEqual(body, "wall")
        self.assertTrue(penetrated)

    def test_target_inside_without_ray_hit_still_flags(self):
        allowed, *_rest = resolve_raw_distance(
            8.0, [], True, 0.5, 0.05)
        self.assertEqual(allowed, 0.5)
        self.assertTrue(_rest[-1])

    def test_multiple_overlapping_bodies_pick_nearest(self):
        # Boundary 3: two colliders stacked on the view axis.
        bodies = [
            make_sphere_body("far-wall", (0.0, 6.0, 0.0), 1.0),
            make_sphere_body("near-wall", (0.0, 4.5, 0.0), 1.0),
        ]
        hits = probe_bodies(bodies)
        ray_bodies = {h.body for h in hits if h.probe == PROBE_RAY}
        self.assertEqual(ray_bodies, {"near-wall", "far-wall"})
        allowed, _, _, body, _ = resolve_raw_distance(
            8.0, hits, False, 0.5, 0.05)
        # Near wall surface at t=3.5, minus camera radius 0.35 and skin 0.05.
        self.assertAlmostEqual(allowed, 3.10, places=6)
        self.assertEqual(body, "near-wall")

    def test_sphere_only_hit_caught_when_ray_grazes(self):
        # A body offset from the view axis: the zero-width ray misses but the
        # fat camera sphere still overlaps it.
        bodies = [make_sphere_body("pillar", (0.45, 8.0, 0.0), 0.3)]
        hits = probe_bodies(bodies, requested=8.0, camera_radius=0.35)
        self.assertTrue(all(h.probe == PROBE_SPHERE for h in hits))
        allowed, _, sphere_hit, body, penetrated = resolve_raw_distance(
            8.0, hits, False, 0.5, 0.05)
        self.assertLess(allowed, 8.0)
        self.assertEqual(body, "pillar")
        self.assertIsNotNone(sphere_hit)
        self.assertTrue(penetrated)

    def test_minimum_distance_is_hard_floor(self):
        bodies = [make_sphere_body("wall", (0.0, 0.2, 0.0), 1.0)]
        hits = probe_bodies(bodies)
        allowed, *_ = resolve_raw_distance(8.0, hits, False, 0.5, 0.05)
        self.assertGreaterEqual(allowed, 0.5)


class SmoothDistanceTests(unittest.TestCase):
    def test_pull_in_is_instant_and_never_inside(self):
        # Geometry appears one frame in: the camera must shrink immediately,
        # even with a large pull-out time constant.
        smoothed = smooth_distance(8.0, 3.0, dt=1.0 / 60.0,
                                   pull_in_time=0.5, pull_out_time=0.5)
        self.assertEqual(smoothed, 3.0)

    def test_pull_out_is_graded(self):
        first = smooth_distance(3.0, 8.0, dt=1.0 / 60.0,
                                pull_out_time=0.18)
        self.assertGreater(first, 3.0)
        self.assertLess(first, 8.0)

    def test_pull_out_converges_without_overshoot(self):
        value = 3.0
        for _ in range(300):
            value = smooth_distance(value, 8.0, 1.0 / 60.0,
                                    pull_out_time=0.18)
        self.assertLess(value, 8.0)
        self.assertAlmostEqual(value, 8.0, places=3)

    def test_zero_dt_returns_target_on_expansion(self):
        self.assertEqual(
            smooth_distance(3.0, 8.0, 0.0, pull_out_time=0.18), 8.0)

    def test_fast_rotation_cannot_push_into_geometry(self):
        # Boundary 4: simulate a 180-degree snap between frames.  Every frame
        # re-probes from scratch, so clamping alone must keep the camera out.
        requested = 8.0
        current = 8.0
        for angle in (0.0, math.pi, math.pi / 2, -math.pi / 2, 0.0):
            view = (math.sin(angle), math.cos(angle), 0.0)
            bodies = [make_sphere_body(
                "wall", (view[0] * 6.0, view[1] * 6.0, 0.0), 1.0)]
            hits = probe_bodies(bodies, view=view, requested=requested)
            allowed, *_ = resolve_raw_distance(
                requested, hits, False, 0.5, 0.05)
            current = min(smooth_distance(current, allowed, 1.0 / 60.0),
                          allowed)
            camera_center = camera_position_for_distance(
                ORIGIN, view, current)
            for body in bodies:
                gap = sphere_sphere_clearance(
                    camera_center, 0.35, body["center"], body["radius"])
                self.assertGreaterEqual(gap, -0.06)


class TableAndLogTests(unittest.TestCase):
    def _row(self, frame, body):
        return DistanceTableRow(
            frame=frame, time=frame / 60.0,
            camera_pos=(0, frame, 0), target_pos=ORIGIN,
            requested_distance=8.0,
            ray_hit_body=body, sphere_hit_body=None, hit_body=body,
            raw_allowed_distance=4.0, actual_distance=4.0,
            penetrated=body is not None)

    def test_table_stores_and_caps_rows(self):
        table = CameraDistanceTable(capacity=4)
        for frame in range(10):
            table.add_row(self._row(frame, "wall"))
        self.assertEqual(len(table.rows), 4)
        self.assertEqual(table.latest.frame, 9)
        self.assertIn("frame", table.format_text())

    def test_table_updates_every_frame(self):
        table = CameraDistanceTable()
        bodies = [make_sphere_body("wall", (0.0, 6.0, 0.0), 1.0)]
        for frame in range(1, 51):
            hits = probe_bodies(bodies)
            allowed, _, _, body, _ = resolve_raw_distance(
                8.0, hits, False, 0.5, 0.05)
            table.add_row(DistanceTableRow(
                frame=frame, time=frame / 60.0,
                camera_pos=(0, allowed, 0), target_pos=ORIGIN,
                requested_distance=8.0, ray_hit_body=body,
                sphere_hit_body=None, hit_body=body,
                raw_allowed_distance=allowed, actual_distance=allowed,
                penetrated=True))
        self.assertEqual(len(table.rows), 50)
        self.assertTrue(all(row.hit_body == "wall" for row in table.rows))

    def test_penetration_log_groups_contiguous_frames(self):
        finished = []
        log = PenetrationLog(callback=finished.append)
        for frame in range(1, 6):
            log.update(frame, frame / 60.0, "wall", 8.0, 4.0)
        self.assertIsNotNone(log.active_event)
        log.update(6, 6 / 60.0, None, 8.0, 8.0)
        self.assertEqual(len(log.events), 1)
        event = log.events[0]
        self.assertEqual((event.start_frame, event.end_frame), (1, 6))
        self.assertEqual(event.frames, 5)
        self.assertEqual(event.body, "wall")
        self.assertEqual(len(finished), 1)

    def test_penetration_log_separates_episodes(self):
        log = PenetrationLog()
        log.update(1, 0.0, "wall", 8.0, 4.0)
        log.update(2, 0.0, None, 8.0, 8.0)
        log.update(3, 0.0, "pillar", 8.0, 5.0)
        log.update(4, 0.0, None, 8.0, 8.0)
        self.assertEqual([e.body for e in log.events], ["wall", "pillar"])

    def test_log_ring_buffer_capacity(self):
        log = PenetrationLog(capacity=3)
        for idx in range(6):
            log.update(idx * 2, 0.0, "wall", 8.0, 4.0)
            log.update(idx * 2 + 1, 0.0, None, 8.0, 8.0)
        self.assertEqual(len(log.events), 3)


class FusedProbeTests(unittest.TestCase):
    def test_pool_reuse_does_not_leak_stale_hits(self):
        bodies = [
            ((5.0 * math.sin(a), 5.0 * math.cos(a), 0.0), 1.2,
             f"wall-{index}")
            for index, a in enumerate(
                2.0 * math.pi * i / 12 for i in range(12))
        ]
        pool = []
        for frame in range(200):
            scene = bodies if frame % 3 else []
            angle = 2.0 * math.pi * frame / 30.0
            view = (math.sin(angle), math.cos(angle), 0.0)
            hits = evaluate_bodies(ORIGIN, view, 8.0, 0.35, scene, pool)
            if not scene:
                self.assertEqual(hits, [])
            else:
                self.assertTrue(all(h.body.startswith("wall-")
                                    for h in hits))
                self.assertTrue(all(h.distance <= 8.0 for h in hits))

    def test_fused_probe_matches_separate_helpers(self):
        bodies = [make_sphere_body("a", (0.0, 5.0, 0.0), 1.0),
                  make_sphere_body("b", (-4.0, 3.0, 0.0), 0.8)]
        fused = evaluate_bodies(
            ORIGIN, VIEW_Y, 8.0, 0.35,
            [(b["center"], b["radius"], b["name"]) for b in bodies], [])
        separate = probe_bodies(bodies)
        self.assertEqual(
            sorted((h.probe, h.body) for h in fused),
            sorted((h.probe, h.body) for h in separate))


if __name__ == "__main__":
    unittest.main(verbosity=2)
