"""Panda3D integration tests for the combined camera controller.

These skip automatically when Panda3D has not been built/installed, so the
source-only math tests remain runnable in every checkout.
"""

import math
import os
import sys
import time

import pytest

core = pytest.importorskip("panda3d.core")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from panda3d.core import (  # noqa: E402
    BitMask32,
    Camera,
    CollisionNode,
    CollisionSphere,
    NodePath,
    Point3,
)

from showutil.CameraCollision import (  # noqa: E402
    EVENT_PENETRATION,
    CameraCollisionSystem,
)


@pytest.fixture
def panda_rig():
    root = NodePath("camera-test-root")
    camera = root.attach_new_node(Camera("camera-test"))
    target = root.attach_new_node("camera-test-target")
    rig = CameraCollisionSystem(
        camera, target, root=root,
        camera_radius=0.35, skin=0.05, min_distance=0.5,
        collide_mask=BitMask32.bit(0),
        table_capacity=5000, log_capacity=5000)
    rig.requested_distance = 8.0
    yield rig, root, camera, target
    rig.destroy()
    root.remove_node()


def make_wall(root, name, position, radius=1.0):
    node = CollisionNode(name)
    node.add_solid(CollisionSphere(Point3(0, 0, 0), radius))
    node.set_into_collide_mask(BitMask32.bit(0))
    wall = root.attach_new_node(node)
    wall.set_pos(*position)
    return wall


def test_first_frame_uses_configured_distance(panda_rig):
    rig, root, camera, target = panda_rig
    distance = rig.update(1.0 / 60.0)
    assert distance == pytest.approx(8.0)
    assert camera.get_y() == pytest.approx(8.0)


def test_wall_shrinks_distance_and_records_hit(panda_rig):
    rig, root, camera, target = panda_rig
    make_wall(root, "wall", (0, 6, 0))
    distance = rig.update(1.0 / 60.0)
    assert distance == pytest.approx(4.6)
    assert rig.table.latest.hit_body == "wall"
    assert rig.table.latest.penetrated is True
    assert camera.get_y() == pytest.approx(4.6)


def test_target_inside_body_collapses_to_minimum(panda_rig):
    rig, root, camera, target = panda_rig
    make_wall(root, "enclosing", (0.1, 0, 0))
    distance = rig.update(1.0 / 60.0)
    assert distance == pytest.approx(rig.core.min_distance)
    assert rig.target_inside is True
    assert rig.table.latest.hit_body == "enclosing"


def test_fast_rotation_between_opposite_walls_stays_safe(panda_rig):
    rig, root, camera, target = panda_rig
    make_wall(root, "north", (0, 6, 0))
    make_wall(root, "south", (0, -6, 0))
    for frame in range(40):
        sign = 1.0 if frame % 2 == 0 else -1.0
        camera.set_pos(0, sign * 8.0, 0)
        camera.look_at(target)
        distance = rig.update(1.0 / 60.0)
        assert distance <= 4.6 + 1e-5
        assert sign * camera.get_y() >= 0.0


def test_external_pose_is_adopted_without_snap(panda_rig):
    rig, root, camera, target = panda_rig
    camera.set_pos(4.0, 4.0, 1.0)
    camera.look_at(target)
    before = camera.get_pos(root)
    rig.update(1.0 / 60.0)
    after = camera.get_pos(root)
    assert (after - before).length() < 0.05


def test_view_switch_is_shortest_and_finishes_exactly(panda_rig):
    rig, root, camera, target = panda_rig
    rig.core.sync_pose(170.0, 5.0, 8.0)
    assert rig.switch_view(-170.0, 25.0, duration=0.2)
    yaws = []
    for _ in range(20):
        rig.update(1.0 / 60.0)
        yaws.append(rig.core.yaw)
    assert all(-180.0 <= yaw <= 180.0 for yaw in yaws)
    assert rig.core.yaw == pytest.approx(-170.0)
    assert rig.core.pitch == pytest.approx(25.0)
    assert rig.transitioning is False


def test_bad_input_never_produces_non_finite_pose(panda_rig):
    rig, root, camera, target = panda_rig
    make_wall(root, "wall", (0, 6, 0))
    rig.update(float("nan"))
    assert rig.degraded is True
    assert math.isfinite(camera.get_y())
    assert not rig.zoom(float("inf"))
    assert not rig.rotate(float("nan"), 0.0)
    rig.update(1.0 / 60.0)
    assert all(math.isfinite(value)
               for value in camera.get_pos(root))


def test_penetration_events_are_coalesced(panda_rig):
    rig, root, camera, target = panda_rig
    events = []
    if rig._messenger is not None:
        rig._messenger.accept(EVENT_PENETRATION,
                              lambda event, duration: events.append(event))
    wall = make_wall(root, "wall", (0, 6, 0))
    for _ in range(5):
        rig.update(1.0 / 60.0)
    wall.remove_node()
    rig.update(1.0 / 60.0)
    assert len(rig.log.events) == 1
    assert rig.log.events[0].frames == 5


def test_thousand_frames_stay_under_one_ms_each(panda_rig):
    rig, root, camera, target = panda_rig
    for index in range(8):
        angle = 2.0 * math.pi * index / 8.0
        make_wall(root, f"wall-{index}",
                  (5.0 * math.sin(angle),
                   5.0 * math.cos(angle), 0.0), 1.2)

    for _ in range(20):
        rig.rotate(4.0, 0.5)
        rig.update(1.0 / 60.0)

    start = time.perf_counter()
    for _ in range(1000):
        rig.rotate(4.0, 0.5)
        rig.update(1.0 / 60.0)
    per_frame_ms = (time.perf_counter() - start) * 1000.0 / 1000.0
    print(f"\nPanda3D camera update: {per_frame_ms:.4f} ms/frame")
    assert per_frame_ms < 1.0
