"""Panda3D integration for collision-safe third-person camera movement.

The controller combines three inputs that commonly race in a third-person
game: orbiting, zooming and camera collision.  It deliberately separates
the requested zoom distance from the collision-resolved distance:

* zoom-out and collision pull-out are damped;
* zoom-in and collision pull-in are applied immediately;
* view presets interpolate over the shortest angular path;
* malformed input is ignored or clamped and reported through ``degraded``.

Typical use::

    from direct.showutil.CameraCollision import CameraCollisionSystem

    rig = CameraCollisionSystem(base.camera, player)
    rig.requested_distance = 8.0
    rig.activate()

    rig.rotate(15.0)
    rig.zoom(1.0)
    rig.switch_view(yaw=120.0, pitch=20.0)

The geometry that blocks the camera must have the configured
``into_collide_mask``.  Both a :class:`CollisionRay` from the target and a
camera-sized :class:`CollisionSphere` are evaluated in one traverser pass, so
thin or glancing geometry cannot slip between a point-ray and the final
camera position.
"""

from __future__ import annotations

import math
import time
from typing import Optional

from panda3d.core import (
    BitMask32,
    CollisionCapsule,
    CollisionHandlerQueue,
    CollisionNode,
    CollisionRay,
    CollisionSphere,
    CollisionTraverser,
    NodePath,
    Point3,
    Vec3,
)

try:
    from .CameraCollisionMath import (
        DEFAULT_CAMERA_RADIUS,
        DEFAULT_DT,
        DEFAULT_LOG_CAPACITY,
        DEFAULT_MAX_DISTANCE,
        DEFAULT_MAX_FRAME_BUDGET_MS,
        DEFAULT_MIN_DISTANCE,
        DEFAULT_PULL_OUT_TIME,
        DEFAULT_SKIN,
        DEFAULT_TABLE_CAPACITY,
        DEFAULT_VIEW_SWITCH_TIME,
        DEFAULT_ZOOM_OUT_TIME,
        PROBE_RAY,
        PROBE_SPHERE,
        CameraRigCore,
        CollisionHit,
        orbit_direction,
        sphere_axis_constraint,
        wrap_angle,
    )
except ImportError:  # Source-tree imports use ``showutil`` as a top package.
    from showutil.CameraCollisionMath import (
        DEFAULT_CAMERA_RADIUS,
        DEFAULT_DT,
        DEFAULT_LOG_CAPACITY,
        DEFAULT_MAX_DISTANCE,
        DEFAULT_MAX_FRAME_BUDGET_MS,
        DEFAULT_MIN_DISTANCE,
        DEFAULT_PULL_OUT_TIME,
        DEFAULT_SKIN,
        DEFAULT_TABLE_CAPACITY,
        DEFAULT_VIEW_SWITCH_TIME,
        DEFAULT_ZOOM_OUT_TIME,
        PROBE_RAY,
        PROBE_SPHERE,
        CameraRigCore,
        CollisionHit,
        orbit_direction,
        sphere_axis_constraint,
        wrap_angle,
    )

TASK_NAME = "CameraCollisionSystem_update"
EVENT_PENETRATION = "camera-penetration"
EVENT_CLEAR = "camera-clear"
EVENT_DEGRADED = "camera-input-degraded"


class CameraCollisionSystem:
    """Collision-safe orbit camera with zoom and view-preset smoothing."""

    def __init__(self, camera: NodePath, target: NodePath,
                 root: Optional[NodePath] = None,
                 camera_radius: float = DEFAULT_CAMERA_RADIUS,
                 min_distance: float = DEFAULT_MIN_DISTANCE,
                 max_distance: float = DEFAULT_MAX_DISTANCE,
                 skin: float = DEFAULT_SKIN,
                 pull_out_time: float = DEFAULT_PULL_OUT_TIME,
                 zoom_out_time: float = DEFAULT_ZOOM_OUT_TIME,
                 view_switch_time: float = DEFAULT_VIEW_SWITCH_TIME,
                 collide_mask: Optional[BitMask32] = None,
                 traverser: Optional[CollisionTraverser] = None,
                 messenger=None,
                 table_capacity: int = DEFAULT_TABLE_CAPACITY,
                 log_capacity: int = DEFAULT_LOG_CAPACITY,
                 frame_budget_ms: float = DEFAULT_MAX_FRAME_BUDGET_MS):
        if camera is None or camera.is_empty():
            raise ValueError("camera NodePath is required")
        if target is None or target.is_empty():
            raise ValueError("target NodePath is required")

        self.camera = NodePath(camera)
        self.target = NodePath(target)
        self.root = (NodePath(root) if root is not None
                     else self.camera.get_top())
        self._collide_mask = (collide_mask if collide_mask is not None
                              else BitMask32.bit(0))
        try:
            frame_budget_ms = float(frame_budget_ms)
        except (TypeError, ValueError, OverflowError):
            frame_budget_ms = DEFAULT_MAX_FRAME_BUDGET_MS
        if not math.isfinite(frame_budget_ms):
            frame_budget_ms = DEFAULT_MAX_FRAME_BUDGET_MS
        self.frame_budget_ms = max(0.0, frame_budget_ms)
        self.last_frame_ms = 0.0

        self.core = CameraRigCore(
            pitch=0.0,
            distance=6.0,
            camera_radius=camera_radius,
            min_distance=min_distance,
            max_distance=max_distance,
            skin=skin,
            pull_out_time=pull_out_time,
            zoom_out_time=zoom_out_time,
            view_switch_time=view_switch_time,
            table_capacity=table_capacity,
            log_capacity=log_capacity,
            on_penetration_closed=self._on_episode_closed)
        self.table = self.core.table
        self.log = self.core.log

        self._messenger = messenger
        self._traverser = (traverser if traverser is not None
                           else CollisionTraverser("cameraCollision"))
        self._build_probes()

        self._target_pos = Point3(0.0, 0.0, 0.0)
        self._camera_pos = Point3(0.0, 0.0, 0.0)
        self._last_applied_pos: Optional[Point3] = None
        self._view_dir = Vec3(0.0, 1.0, 0.0)
        self._hits: list[CollisionHit] = []
        self._task = None

    # -- setup ---------------------------------------------------------

    def _build_probes(self) -> None:
        ray_node = CollisionNode("cameraCollisionRay")
        ray_node.set_into_collide_mask(BitMask32.all_off())
        self._ray_solid = CollisionRay(Point3(0.0, 0.0, 0.0),
                                       Vec3(0.0, 1.0, 0.0))
        ray_node.add_solid(self._ray_solid)
        self.ray_collider = NodePath(ray_node)
        self.ray_collider.reparent_to(self.root)

        sphere_node = CollisionNode("cameraCollisionCapsule")
        sphere_node.set_into_collide_mask(BitMask32.all_off())
        self._sphere_solid = CollisionCapsule(
            Point3(0.0, 0.0, 0.0), Point3(0.0, 1.0, 0.0),
            self.core.camera_radius)
        sphere_node.add_solid(self._sphere_solid)
        self.sphere_collider = NodePath(sphere_node)
        self.sphere_collider.reparent_to(self.root)

        self._ray_queue = CollisionHandlerQueue()
        self._sphere_queue = CollisionHandlerQueue()
        self._traverser.add_collider(self.ray_collider, self._ray_queue)
        self._traverser.add_collider(self.sphere_collider,
                                     self._sphere_queue)
        self.set_collide_mask(self._collide_mask)

    def set_collide_mask(self, mask: BitMask32) -> None:
        self._collide_mask = mask
        self.ray_collider.node().set_from_collide_mask(mask)
        self.sphere_collider.node().set_from_collide_mask(mask)

    # -- public state --------------------------------------------------

    @property
    def collide_mask(self) -> BitMask32:
        return self._collide_mask

    @collide_mask.setter
    def collide_mask(self, mask: BitMask32) -> None:
        self._collide_mask = mask
        if hasattr(self, "ray_collider"):
            self.ray_collider.node().set_from_collide_mask(mask)
            self.sphere_collider.node().set_from_collide_mask(mask)

    @property
    def requested_distance(self) -> float:
        return self.core.requested_distance

    @requested_distance.setter
    def requested_distance(self, value: float) -> None:
        self.core.set_requested_distance(value)
        if self.core.frame == 0:
            # Before the first frame there is no previous zoom state to
            # damp, so treat the configured distance as the starting pose.
            distance = self.core.requested_distance
            self.core.actual_distance = distance
            self.core.zoom_distance = distance

    @property
    def actual_distance(self) -> float:
        return self.core.actual_distance

    @property
    def target_inside(self) -> bool:
        return self.core.target_inside

    @property
    def enabled(self) -> bool:
        return self.core.enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.core.enabled = bool(value)

    @property
    def degraded(self) -> bool:
        return self.core.degraded

    @property
    def transitioning(self) -> bool:
        return self.core.transitioning

    @property
    def frame(self) -> int:
        return self.core.frame

    @property
    def simulated_time(self) -> float:
        return self.core.time

    # -- control API ---------------------------------------------------

    def rotate(self, yaw_delta: float,
               pitch_delta: float = 0.0) -> bool:
        ok = self.core.rotate(yaw_delta, pitch_delta)
        if not ok:
            self._emit_degraded("rotate")
        return ok

    def zoom(self, amount: float, step_scale: float = 0.12) -> bool:
        ok = self.core.zoom(amount, step_scale)
        if not ok:
            self._emit_degraded("zoom")
        return ok

    def switch_view(self, yaw: float, pitch: float,
                    duration: Optional[float] = None,
                    distance: Optional[float] = None) -> bool:
        ok = self.core.switch_view(yaw, pitch, duration, distance)
        if not ok:
            self._emit_degraded("switch_view")
        return ok

    def set_target(self, target) -> bool:
        if isinstance(target, NodePath):
            self.target = NodePath(target)
            return True
        ok = self.core.set_target(target)
        if not ok:
            self._emit_degraded("target")
        return ok

    def sync_from_camera(self) -> bool:
        """Adopt the camera's current orbit angle and distance.

        This is used for the first frame and when another system (or a test)
        has moved the camera between updates, so enabling the controller
        never introduces a visible snap.
        """
        target = self.target.get_pos(self.root)
        camera = self.camera.get_pos(self.root)
        dx = camera.x - target.x
        dy = camera.y - target.y
        dz = camera.z - target.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not math.isfinite(distance) or distance <= 1e-6:
            return False
        yaw = wrap_angle(math.degrees(math.atan2(dx, dy)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, dz / distance))))
        self.core.sync_pose(yaw, pitch, distance)
        return True

    # -- lifecycle -----------------------------------------------------

    def activate(self, task_mgr=None) -> None:
        if self._task is not None:
            return
        if task_mgr is None:
            from direct.task.TaskManagerGlobal import taskMgr
            task_mgr = taskMgr
        self._task = task_mgr.add(self._task_update, TASK_NAME)

    def deactivate(self, task_mgr=None) -> None:
        if self._task is None:
            return
        try:
            self._task.remove()
        except Exception:
            if task_mgr is None:
                from direct.task.TaskManagerGlobal import taskMgr
                task_mgr = taskMgr
            task_mgr.remove(TASK_NAME)
        self._task = None

    def destroy(self) -> None:
        self.deactivate()
        self.log.flush(self.frame, self.simulated_time)
        self._traverser.remove_collider(self.ray_collider)
        self._traverser.remove_collider(self.sphere_collider)
        self.ray_collider.remove_node()
        self.sphere_collider.remove_node()

    def _task_update(self, task):
        self.update(getattr(task, "dt", DEFAULT_DT), getattr(task, "time", None))
        return task.cont

    # -- per-frame update ---------------------------------------------

    def _sync_if_external_move(self) -> None:
        if self.core.transitioning or self._last_applied_pos is None:
            return
        observed = self.camera.get_pos(self.root)
        delta = observed - self._last_applied_pos
        if delta.length_squared() > 1e-10:
            # The camera moved between frames.  Treat that pose as input
            # rather than fighting the owning character controller.
            self.sync_from_camera()

    def _camera_task_dt(self, fallback: float = DEFAULT_DT) -> float:
        if fallback is not None:
            return fallback
        try:
            from direct.task.TaskManagerGlobal import taskMgr
            return float(taskMgr.clock.getDt())
        except Exception:
            return DEFAULT_DT

    def update(self, dt: float = DEFAULT_DT,
               simulation_time: Optional[float] = None) -> float:
        """Advance one frame and return the resolved camera distance."""
        start = time.perf_counter()
        if simulation_time is None and dt is None:
            dt = self._camera_task_dt(dt)

        target = self.target.get_pos(self.root)
        self._target_pos = target
        self.core.set_target((target.x, target.y, target.z))

        if self.core.frame == 0:
            self.sync_from_camera()
        else:
            self._sync_if_external_move()

        direction = orbit_direction(self.core.yaw, self.core.pitch)
        self._view_dir = Vec3(*direction)
        zoom_distance = self.core.zoom_distance

        self.ray_collider.set_pos(target)
        self._ray_solid.set_origin(Point3(0.0, 0.0, 0.0))
        self._ray_solid.set_direction(self._view_dir)
        self.sphere_collider.set_pos(Point3(0.0, 0.0, 0.0))
        self._sphere_solid.set_point_a(target)
        self._sphere_solid.set_point_b(Point3(
            target.x + direction[0] * zoom_distance,
            target.y + direction[1] * zoom_distance,
            target.z + direction[2] * zoom_distance))

        self._traverser.traverse(self.root)
        self._collect_hits(zoom_distance)

        result = self.core.update(
            dt, hits=self._hits, frame_budget_ms=self.frame_budget_ms)
        self._camera_pos = Point3(*result.camera_pos)
        self.camera.set_pos(self.root, self._camera_pos)
        self.camera.look_at(self.target)
        self._last_applied_pos = Point3(self._camera_pos)
        self.last_frame_ms = (time.perf_counter() - start) * 1000.0
        if self.last_frame_ms > self.frame_budget_ms:
            self.core.over_budget_count += 1
        return result.actual_distance

    # -- probe result translation -------------------------------------

    def _entry_body_name(self, entry) -> str:
        into_node = entry.get_into_node_path()
        name = into_node.get_name()
        return name if name else into_node.node().get_type().get_name()

    def _point_to_axis_distance(self, point) -> float:
        view = self._view_dir
        return ((point.x - self._target_pos.x) * view.x
                + (point.y - self._target_pos.y) * view.y
                + (point.z - self._target_pos.z) * view.z)

    def _collect_hits(self, requested: float) -> None:
        hits = self._hits
        hits.clear()

        ray_queue = self._ray_queue
        ray_queue.sort_entries()
        for entry in ray_queue.get_entries():
            point_local = entry.get_surface_point(self.ray_collider)
            point = self.root.get_relative_point(
                self.ray_collider, point_local)
            distance = self._point_to_axis_distance(point)
            if distance < -self.core.skin:
                continue
            hits.append(CollisionHit(
                probe=PROBE_RAY,
                body=self._entry_body_name(entry),
                distance=max(0.0, float(distance)),
                point=(point.x, point.y, point.z)))

        target = (self._target_pos.x, self._target_pos.y,
                  self._target_pos.z)
        view = (self._view_dir.x, self._view_dir.y, self._view_dir.z)
        for entry in self._sphere_queue.get_entries():
            solid = entry.get_into()
            if isinstance(solid, CollisionSphere):
                center_root = self.root.get_relative_point(
                    entry.get_into_node_path(), solid.get_center())
                distance = sphere_axis_constraint(
                    target, view, requested, self.core.camera_radius,
                    (center_root.x, center_root.y, center_root.z),
                    solid.get_radius())
                if distance is None:
                    continue
            else:
                contact_local = entry.get_surface_point(
                    self.sphere_collider)
                contact = self.root.get_relative_point(
                    self.sphere_collider, contact_local)
                # The capsule already includes the camera radius.  The
                # contact's projection is therefore the latest safe camera
                # center along this axis; resolve_raw_distance subtracts the
                # final skin margin.
                distance = self._point_to_axis_distance(contact)
            hits.append(CollisionHit(
                probe=PROBE_SPHERE,
                body=self._entry_body_name(entry),
                distance=float(distance),
                point=None))

    # -- events/debug --------------------------------------------------

    def _emit_degraded(self, source: str) -> None:
        if self._messenger is not None:
            self._messenger.send(EVENT_DEGRADED, [source])

    def _on_episode_closed(self, event) -> None:
        if self._messenger is None:
            return
        duration = 0.0
        if event.end_time is not None:
            duration = max(0.0, event.end_time - event.start_time)
        self._messenger.send(EVENT_PENETRATION, [event, duration])
        self._messenger.send(EVENT_CLEAR, [event])

    def show_debug(self) -> None:
        self.ray_collider.show()
        self.sphere_collider.show()

    def hide_debug(self) -> None:
        self.ray_collider.hide()
        self.sphere_collider.hide()


# A descriptive alias for code that treats this as a general camera rig.
CameraRigController = CameraCollisionSystem


__all__ = [
    "CameraCollisionSystem",
    "CameraRigController",
    "EVENT_CLEAR",
    "EVENT_DEGRADED",
    "EVENT_PENETRATION",
    "TASK_NAME",
]
