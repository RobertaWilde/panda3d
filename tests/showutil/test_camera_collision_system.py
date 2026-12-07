""" Integration tests for the Panda3D CameraCollisionSystem.

These require a built Panda3D (the standard tests/conftest.py ``base``
fixture) and are skipped automatically when ``panda3d`` cannot be imported,
so the same test directory still runs in source-only checkouts.
"""

import os
import sys

import pytest

core = pytest.importorskip("panda3d.core")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from panda3d.core import (  # noqa: E402
    BitMask32,
    CollisionNode,
    CollisionSphere,
    NodePath,
    Point3,
    Vec3,
)

from showutil.CameraCollision import (  # noqa: E402
    EVENT_CLEAR,
    EVENT_PENETRATION,
    CameraCollisionSystem,
)


def _make_wall(base, name, position, radius, mask):
    node = CollisionNode(name)
    node.add_solid(CollisionSphere(Point3(0, 0, 0), radius))
    node.set_into_collide_mask(mask)
    wall = NodePath(node)
    wall.reparent_to(base.render)  # noqa: F821 (pytest fixture)
    wall.set_pos(*position)
    return wall


@pytest.fixture
def rig(base):
    target = base.render.attach_new_node("cameraTarget")
    system = CameraCollisionSystem(
        base.camera, target, root=base.render,
        camera_radius=0.35, skin=0.05, min_distance=0.5,
        collide_mask=BitMask32.bit(0),
        messenger=base.messenger)
    system.requested_distance = 8.0
    yield system
    system.destroy()
    target.remove_node()


def _frame(rig, base, target_pos=(0, 0, 0), view_y=1.0):
    rig.target.set_pos(*target_pos)
    base.camera.set_pos(0, view_y * rig.requested_distance, 0)
    base.camera.look_at(rig.target)
    return rig.update(1.0 / 60.0)


def test_no_obstruction_keeps_requested_distance(rig, base):
    distance = _frame(rig, base)
    self = rig.table.latest
    assert self.hit_body is None
    assert distance == pytest.approx(8.0)
    assert self.actual_distance == pytest.approx(8.0)


def test_wall_shrinks_distance_and_records_table_row(rig, base):
    _make_wall(base, "wall", (0, 6, 0), 1.0, rig.collide_mask)
    distance = _frame(rig, base)
    row = rig.table.latest
    assert distance < 8.0
    assert row.hit_body == "wall"
    assert row.ray_hit_body == "wall"
    assert row.penetrated is True
    assert row.actual_distance == distance
    # The camera must stay in front of the wall's near surface (t = 5).
    assert base.camera.get_y() < 5.0


def test_camera_pressed_against_surface_keeps_clearance(rig, base):
    # Wall surface lands exactly on the requested camera center at t = 8.
    _make_wall(base, "flush-wall", (0, 8.35, 0), 0.35, rig.collide_mask)
    _frame(rig, base)
    row = rig.table.latest
    assert row.penetrated is True
    assert row.actual_distance <= 8.0 - rig.skin


def test_target_inside_wall_collapses_to_minimum(rig, base):
    _make_wall(base, "enclosing", (0.1, 0, 0), 1.0, rig.collide_mask)
    distance = _frame(rig, base)
    assert distance == rig.min_distance
    assert rig.table.latest.hit_body == "enclosing"
    assert rig.target_inside is True


def test_multiple_overlapping_bodies_pick_nearest(rig, base):
    _make_wall(base, "far-wall", (0, 6, 0), 1.0, rig.collide_mask)
    _make_wall(base, "near-wall", (0, 4.5, 0), 1.0, rig.collide_mask)
    _frame(rig, base)
    assert rig.table.latest.hit_body == "near-wall"


def test_fast_rotation_never_ends_inside_geometry(rig, base):
    _make_wall(base, "north", (0, 6, 0), 1.0, rig.collide_mask)
    _make_wall(base, "south", (0, -6, 0), 1.0, rig.collide_mask)
    for frame in range(20):
        sign = 1.0 if frame % 2 == 0 else -1.0
        base.camera.set_pos(0, sign * rig.requested_distance, 0)
        base.camera.look_at(rig.target)
        rig.update(1.0 / 60.0)
        row = rig.table.latest
        assert row.penetrated is True
        # Camera always remains on its own side of the target.
        assert sign * base.camera.get_y() >= 0.0


def test_penetration_episode_emits_event(rig, base):
    events = []
    clears = []
    base.messenger.accept(EVENT_PENETRATION,
                          lambda event, duration: events.append((event,
                                                                 duration)))
    base.messenger.accept(EVENT_CLEAR, lambda event: clears.append(event))
    wall = _make_wall(base, "wall", (0, 6, 0), 1.0, rig.collide_mask)
    for _ in range(5):
        _frame(rig, base)
    wall.remove_node()
    _frame(rig, base)
    base.event_mgr.do_events()
    assert len(events) == 1
    event, duration = events[0]
    assert event.body == "wall"
    assert event.frames == 5
    assert duration > 0.0
    assert len(clears) == 1
    assert clears[0] is event


def test_table_grows_every_frame(rig, base):
    _make_wall(base, "wall", (0, 6, 0), 1.0, rig.collide_mask)
    for _ in range(10):
        _frame(rig, base)
    assert len(rig.table.rows) == 10
    text = rig.table.format_text()
    assert "wall" in text and "frame" in text


def test_collide_mask_filters_geometry(rig, base):
    _make_wall(base, "ignored", (0, 6, 0), 1.0, BitMask32.bit(1))
    _frame(rig, base)
    assert rig.table.latest.hit_body is None


def test_disabled_system_does_not_move_camera(rig, base):
    _make_wall(base, "wall", (0, 6, 0), 1.0, rig.collide_mask)
    rig.enabled = False
    distance = _frame(rig, base)
    assert distance == 8.0
