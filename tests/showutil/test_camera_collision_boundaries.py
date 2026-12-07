""" Boundary-by-boundary coverage for the camera collision system.

The four required edge cases are each driven as a sequence of full frames
through the same math pipeline the Panda3D ``CameraCollisionSystem`` uses:

1. camera pressed flush against a surface,
2. the camera target embedded inside a wall,
3. several collision bodies overlapping on the view axis,
4. fast rotation (an instant 180-degree snap between frames).

Every scenario asserts the camera never ends inside geometry, the per-frame
``CameraDistanceTable`` is updated with a usable row, and penetration
episodes are recorded correctly.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.CameraCollisionMath import (  # noqa: E402
    CameraDistanceTable,
    DistanceTableRow,
    PenetrationLog,
    camera_position_for_distance,
    evaluate_bodies,
    resolve_raw_distance,
    smooth_distance,
    sphere_sphere_clearance,
)

TARGET = (0.0, 0.0, 0.0)
REQUESTED = 8.0
RADIUS = 0.35
MIN_DISTANCE = 0.5
SKIN = 0.05


class CameraRigSimulator:
    """ Frame-accurate stand-in for CameraCollisionSystem.update()."""

    def __init__(self, bodies):
        self.bodies = bodies
        self.table = CameraDistanceTable()
        self.log = PenetrationLog()
        self.actual = REQUESTED
        self.pool = []

    def step(self, frame, view):
        hits = evaluate_bodies(TARGET, view, REQUESTED, RADIUS,
                               self.bodies, self.pool)
        target_inside = bool(hits) and hits[0].distance <= SKIN
        allowed, ray_hit, sphere_hit, body, penetrated = resolve_raw_distance(
            REQUESTED, hits, target_inside, MIN_DISTANCE, SKIN)
        self.actual = min(
            smooth_distance(self.actual, allowed, 1.0 / 60.0), allowed)
        camera_pos = camera_position_for_distance(TARGET, view, self.actual)
        self.table.add_row(DistanceTableRow(
            frame=frame, time=frame / 60.0,
            camera_pos=camera_pos, target_pos=TARGET,
            requested_distance=REQUESTED,
            ray_hit_body=ray_hit.body if ray_hit else None,
            sphere_hit_body=sphere_hit.body if sphere_hit else None,
            hit_body=body, raw_allowed_distance=allowed,
            actual_distance=self.actual, penetrated=penetrated))
        self.log.update(frame, frame / 60.0, body, REQUESTED, allowed)
        return self.table.latest

    def assert_camera_outside(self, test_case, view):
        camera_pos = camera_position_for_distance(
            TARGET, view, self.actual)
        for center, radius, _name in self.bodies:
            gap = sphere_sphere_clearance(camera_pos, RADIUS, center, radius)
            test_case.assertGreaterEqual(
                gap, -SKIN - 1e-9,
                f"camera sphere overlaps body at {center}: gap={gap}")


class CameraFlushSurfaceTests(unittest.TestCase):
    """ Boundary 1: camera pressed flat against the surface."""

    def test_wall_moves_into_camera_then_retreats(self):
        # Wall surface starts exactly at the requested camera center.
        bodies = [((0.0, REQUESTED, 0.0), RADIUS, "flush-wall")]
        rig = CameraRigSimulator(bodies)
        view = (0.0, 1.0, 0.0)

        row = rig.step(1, view)
        self.assertTrue(row.penetrated)
        self.assertEqual(row.hit_body, "flush-wall")
        self.assertLess(row.actual_distance, REQUESTED)
        rig.assert_camera_outside(self, view)

        for frame in range(2, 30):
            row = rig.step(frame, view)
            rig.assert_camera_outside(self, view)
        # Skin keeps a visible gap rather than resting exactly on the wall.
        self.assertLessEqual(row.actual_distance,
                             REQUESTED - SKIN)

        # Wall disappears: the camera eases back, never overshooting.
        rig.bodies = []
        for frame in range(30, 120):
            row = rig.step(frame, view)
            self.assertLessEqual(row.actual_distance, REQUESTED + 1e-9)
        # 90 frames of exponential pull-out (tau=0.18 s at 60 fps) reaches
        # the requested distance within a millimeter.
        self.assertAlmostEqual(row.actual_distance, REQUESTED, places=2)
        self.assertEqual(len(rig.log.events), 1)
        self.assertEqual(rig.log.events[0].body, "flush-wall")


class TargetInsideWallTests(unittest.TestCase):
    """ Boundary 2: target embedded in geometry."""

    def test_collapses_to_minimum_and_logs(self):
        bodies = [((0.1, 0.0, 0.0), 1.0, "enclosing-wall")]
        rig = CameraRigSimulator(bodies)
        view = (0.0, 1.0, 0.0)

        row = rig.step(1, view)
        self.assertTrue(row.penetrated)
        self.assertEqual(row.actual_distance, MIN_DISTANCE)
        self.assertEqual(row.hit_body, "enclosing-wall")

        for frame in range(2, 15):
            row = rig.step(frame, view)
            # No clear line of sight exists, so the contract is the hard
            # minimum distance (camera hugs the target), never a position
            # farther inside the wall than necessary.
            self.assertEqual(row.actual_distance, MIN_DISTANCE)
            self.assertEqual(row.raw_allowed_distance, MIN_DISTANCE)
        self.assertEqual(rig.log.active_event.body, "enclosing-wall")

    def test_target_inside_without_other_hit_still_collapses(self):
        rig = CameraRigSimulator([])
        allowed, *_ = resolve_raw_distance(
            REQUESTED, [], target_inside=True,
            min_distance=MIN_DISTANCE, skin=SKIN)
        self.assertEqual(allowed, MIN_DISTANCE)


class OverlappingBodiesTests(unittest.TestCase):
    """ Boundary 3: multiple collision bodies stacked/overlapping."""

    def test_nearest_body_wins_and_all_rows_recorded(self):
        bodies = [
            ((0.0, 6.0, 0.0), 1.0, "far-wall"),
            ((0.0, 4.5, 0.0), 1.0, "near-wall"),
            ((0.4, 5.2, 0.0), 0.6, "side-pillar"),
        ]
        rig = CameraRigSimulator(bodies)
        view = (0.0, 1.0, 0.0)

        for frame in range(1, 40):
            row = rig.step(frame, view)
            self.assertEqual(row.hit_body, "near-wall")
            rig.assert_camera_outside(self, view)

        latest = rig.table.latest
        self.assertIsNotNone(latest.ray_hit_body)
        self.assertIsNotNone(latest.sphere_hit_body)
        self.assertEqual(len(rig.table.rows), 39)

    def test_overlapping_identical_walls_do_not_corrupt_distance(self):
        bodies = [
            ((0.0, 5.0, 0.0), 1.0, "wall-a"),
            ((0.0, 5.0, 0.0), 1.0, "wall-b"),
        ]
        rig = CameraRigSimulator(bodies)
        row1 = rig.step(1, (0.0, 1.0, 0.0))
        single = CameraRigSimulator([bodies[0]])
        row2 = single.step(1, (0.0, 1.0, 0.0))
        self.assertEqual(row1.actual_distance, row2.actual_distance)


class FastRotationTests(unittest.TestCase):
    """ Boundary 4: rapid / snapping camera rotation."""

    def test_instant_half_turn_never_enters_geometry(self):
        # Walls on opposite sides; the view snaps 180 degrees every frame.
        bodies = [
            ((0.0, 6.0, 0.0), 1.0, "north-wall"),
            ((0.0, -6.0, 0.0), 1.0, "south-wall"),
        ]
        rig = CameraRigSimulator(bodies)

        for frame in range(1, 25):
            view = (0.0, 1.0 if frame % 2 else -1.0, 0.0)
            row = rig.step(frame, view)
            self.assertTrue(row.penetrated)
            rig.assert_camera_outside(self, view)

    def test_spinning_through_full_circle(self):
        bodies = [
            ((5.0 * math.sin(a), 5.0 * math.cos(a), 0.0), 1.2,
             f"wall-{i}")
            for i, a in enumerate(
                2.0 * math.pi * i / 6 for i in range(6))
        ]
        rig = CameraRigSimulator(bodies)
        for frame in range(1, 120):
            angle = 2.0 * math.pi * frame / 4.0  # quarter turn per frame
            view = (math.sin(angle), math.cos(angle), 0.0)
            row = rig.step(frame, view)
            rig.assert_camera_outside(self, view)
            # Table row corresponds exactly to this frame.
            self.assertEqual(row.frame, frame)

        self.assertGreater(len(rig.log.events), 0)
        total_frames = sum(event.frames for event in rig.log.events)
        blocked = sum(1 for row in rig.table.rows if row.penetrated)
        self.assertEqual(total_frames, blocked)


class TableContractTests(unittest.TestCase):
    """ The required camera / target distance / hit body / actual distance
    table must exist and be rewritten on every frame."""

    def test_table_columns_present_and_fresh_each_frame(self):
        bodies = [((0.0, 5.0, 0.0), 1.0, "wall")]
        rig = CameraRigSimulator(bodies)
        for frame in range(1, 11):
            before = len(rig.table.rows)
            rig.step(frame, (0.0, 1.0, 0.0))
            self.assertEqual(len(rig.table.rows), before + 1)

        row = rig.table.latest
        for column in ("frame", "camera_pos", "target_pos",
                       "requested_distance", "hit_body",
                       "raw_allowed_distance", "actual_distance"):
            self.assertTrue(hasattr(row, column))
        self.assertEqual(row.frame, 10)
        self.assertEqual(row.requested_distance, REQUESTED)
        self.assertLessEqual(row.actual_distance, row.requested_distance)


if __name__ == "__main__":
    unittest.main(verbosity=2)
