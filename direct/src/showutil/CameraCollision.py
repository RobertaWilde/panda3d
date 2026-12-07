""" Third-person camera collision and wall-clip avoidance for Panda3D.

Typical usage::

    from direct.showutil.CameraCollision import CameraCollisionSystem

    camera_rig = CameraCollisionSystem(base.camera, target_node,
                                       camera_radius=0.4)
    # Geometry that should block the camera gets into_collide_mask()
    camera_rig.collide_mask = BitMask32.bit(0)
    camera_rig.activate()                 # adds the per-frame task
    ...
    camera_rig.requested_distance = 8.0  # zoom input writes here

Every frame the system:

1. casts a :class:`~panda3d.core.CollisionRay` from the camera target along
   the view axis (line-of-sight probe),
2. casts a :class:`~panda3d.core.CollisionSphere` positioned at the would-be
   camera location (volume probe, catches thin/angled geometry),
3. shrinks the camera-target distance through
   :func:`direct.showutil.CameraCollisionMath.resolve_raw_distance`,
4. smooths the recovery through
   :func:`direct.showutil.CameraCollisionMath.smooth_distance` (instant
   pull-in, eased pull-out) and writes the final camera position,
5. appends a row to :attr:`CameraCollisionSystem.table` and records
   contiguous penetration episodes in :attr:`CameraCollisionSystem.log`.

The two probes share one :class:`~panda3d.core.CollisionTraverser` and only
   allocate entry lists; per-frame allocation is otherwise avoided so the
   1000-frame detection budget stays well below 2 ms.
"""

from __future__ import annotations

from panda3d.core import (
    BitMask32,
    CollisionHandlerQueue,
    CollisionNode,
    CollisionRay,
    CollisionSphere,
    CollisionTraverser,
    NodePath,
    Point3,
    Vec3,
)

from direct.showutil.CameraCollisionMath import (
    DEFAULT_CAMERA_RADIUS,
    DEFAULT_MIN_DISTANCE,
    DEFAULT_PULL_IN_TIME,
    DEFAULT_PULL_OUT_TIME,
    DEFAULT_SKIN,
    DEFAULT_TABLE_CAPACITY,
    DEFAULT_LOG_CAPACITY,
    PROBE_RAY,
    PROBE_SPHERE,
    CameraDistanceTable,
    CollisionHit,
    DistanceTableRow,
    PenetrationLog,
    camera_position_for_distance,
    resolve_raw_distance,
    sphere_axis_constraint,
    smooth_distance,
)

TASK_NAME = "CameraCollisionSystem_update"
EVENT_PENETRATION = "camera-penetration"
EVENT_CLEAR = "camera-clear"


class CameraCollisionSystem:
    """ Keeps a third-person camera outside of tagged collision geometry.

    Parameters
    ----------
    camera:
        The camera (or camera-rig) NodePath that gets repositioned every
        frame.  Its orientation must already be driven by orbit input; this
        system only moves it along its own view axis.
    target:
        NodePath the camera looks at and measures distances from.
    root:
        Scene root the collision traverser walks.  Defaults to ``render``.
    camera_radius:
        Radius of the sphere probe, i.e. how fat a clearance the camera
        requires around itself.
    min_distance, skin:
        Hard minimum camera-target distance and extra gap kept from any
        surface (prevents z-fighting when pressed flush against a wall).
    pull_in_time, pull_out_time:
        Smoothing time constants in seconds.  Pull-in defaults to zero
        (immediate, so no frame can end inside geometry); pull-out eases the
        camera back when the obstruction disappears.
    collide_mask:
        ``BitMask32`` matched against the ``into_collide_mask`` of scene
        geometry.  Defaults to bit 0.
    """

    def __init__(self, camera: NodePath, target: NodePath,
                 root: NodePath | None = None,
                 camera_radius: float = DEFAULT_CAMERA_RADIUS,
                 min_distance: float = DEFAULT_MIN_DISTANCE,
                 skin: float = DEFAULT_SKIN,
                 pull_in_time: float = DEFAULT_PULL_IN_TIME,
                 pull_out_time: float = DEFAULT_PULL_OUT_TIME,
                 collide_mask: BitMask32 | None = None,
                 traverser: CollisionTraverser | None = None,
                 messenger=None,
                 table_capacity: int = DEFAULT_TABLE_CAPACITY,
                 log_capacity: int = DEFAULT_LOG_CAPACITY):
        if not camera or not target:
            raise ValueError("camera and target NodePaths are required")

        self.camera = camera
        self.target = target
        # Default to the scene graph the camera lives in.
        self.root = root if root is not None else camera.get_top()

        self.camera_radius = float(camera_radius)
        self.min_distance = float(min_distance)
        self.skin = float(skin)
        self.pull_in_time = float(pull_in_time)
        self.pull_out_time = float(pull_out_time)
        self.collide_mask = (
            collide_mask if collide_mask is not None else BitMask32.bit(0))

        #: Desired (unobstructed) camera-target distance; zoom code writes
        #: here.  The actual distance after collision resolution is exposed
        #: through :attr:`actual_distance`.
        self.requested_distance = 6.0
        self.actual_distance = self.requested_distance

        self.enabled = True
        self.frame = 0
        self.simulated_time = 0.0
        self.target_inside = False

        self.table = CameraDistanceTable(capacity=table_capacity)
        self.log = PenetrationLog(
            capacity=log_capacity,
            callback=self._on_episode_closed)
        # Lazy import keeps this module importable without a running ShowBase.
        self._messenger = messenger

        self._traverser = traverser or CollisionTraverser("cameraCollision")
        self._build_probes()

        # Reused every frame to keep the hot path allocation-free.
        self._hits: list[CollisionHit] = []
        self._target_pos = Point3(0, 0, 0)
        self._camera_pos = Point3(0, 0, 0)
        self._view_dir = Vec3(0, 1, 0)

    # ------------------------------------------------------------------ setup

    def _build_probes(self) -> None:
        # Ray probe: originates at the target, points toward the camera.
        ray_node = CollisionNode("cameraCollisionRay")
        # Probe nodes are from-colliders: never let anything collide into
        # them, and select scene geometry through the from-collide mask.
        ray_node.set_into_collide_mask(BitMask32.all_off())
        self._ray_solid = CollisionRay(Point3(0, 0, 0), Vec3(0, 1, 0))
        ray_node.add_solid(self._ray_solid)
        self.ray_collider = NodePath(ray_node)
        self.ray_collider.reparent_to(self.root)

        # Sphere probe: a fat camera placed at the requested distance.
        sphere_node = CollisionNode("cameraCollisionSphere")
        sphere_node.set_into_collide_mask(BitMask32.all_off())
        self._sphere_solid = CollisionSphere(
            Point3(0, 0, 0), self.camera_radius)
        sphere_node.add_solid(self._sphere_solid)
        self.sphere_collider = NodePath(sphere_node)
        self.sphere_collider.reparent_to(self.root)

        self._ray_queue = CollisionHandlerQueue()
        self._sphere_queue = CollisionHandlerQueue()
        self._traverser.add_collider(self.ray_collider, self._ray_queue)
        self._traverser.add_collider(self.sphere_collider, self._sphere_queue)

        self.set_collide_mask(self.collide_mask)

    def set_collide_mask(self, mask: BitMask32) -> None:
        """ Restrict both probes to scene geometry carrying ``mask``.

        The mask is installed as the ``from_collide_mask`` on each probe
        node, which Panda3D ANDs with the candidate geometry's
        ``into_collide_mask`` during traversal.
        """
        self.collide_mask = mask
        self.ray_collider.node().set_from_collide_mask(mask)
        self.sphere_collider.node().set_from_collide_mask(mask)

    # --------------------------------------------------------------- lifecycle

    def activate(self, task_mgr=None) -> None:
        """ Register the per-frame update task (idempotent)."""
        if task_mgr is None:
            from direct.task.Task import taskMgr
            task_mgr = taskMgr
        task_mgr.add(self._task, TASK_NAME)

    def deactivate(self, task_mgr=None) -> None:
        if task_mgr is None:
            from direct.task.Task import taskMgr
            task_mgr = taskMgr
        task_mgr.remove(TASK_NAME)

    def destroy(self) -> None:
        try:
            self.deactivate()
        except Exception:
            pass
        self.log.flush(self.frame, self.simulated_time)
        self._traverser.remove_collider(self.ray_collider)
        self._traverser.remove_collider(self.sphere_collider)
        self.ray_collider.remove_node()
        self.sphere_collider.remove_node()

    # ---------------------------------------------------------------- per-frame

    def _task(self, task):
        self.update(task.time)
        return task.cont

    def update(self, dt: float) -> float:
        """ Run one collision frame and return the resolved camera distance.

        Safe to call manually (e.g. from tests) with an explicit delta time.
        """
        self.frame += 1
        self.simulated_time += max(dt, 0.0)
        dt = max(dt, 0.0)

        requested = max(self.min_distance, float(self.requested_distance))
        if self.frame == 1:
            # First frame: adopt the requested distance immediately instead
            # of easing out from the constructor default.
            self.actual_distance = requested

        if not self.enabled:
            return self.actual_distance

        self.target.get_pos(self.root, self._target_pos)
        # View axis: from the target toward where the camera wants to be.
        # Panda cameras look down their local +Y; transform that into the
        # root space in which the probes live.
        view = self.root.get_relative_vector(self.camera, Vec3.forward())
        self._view_dir = view

        # Aim both probes in root space.  The sphere is parked at the
        # requested distance so overlapping/angled bodies that the thin ray
        # skims are still caught.
        self.ray_collider.set_pos(self._target_pos)
        self._ray_solid.set_origin(Point3(0, 0, 0))
        self._ray_solid.set_direction(Vec3(view))
        self.sphere_collider.set_pos(Point3(
            self._target_pos.x + view.x * requested,
            self._target_pos.y + view.y * requested,
            self._target_pos.z + view.z * requested))

        self._traverser.traverse(self.root)

        hits = self._hits
        hits.clear()
        self._collect_ray_hits(hits)
        self._collect_sphere_hits(hits, view, requested)
        self.target_inside = self._detect_target_inside()

        allowed, ray_hit, sphere_hit, active_body, penetrated = \
            resolve_raw_distance(
                requested, hits, self.target_inside,
                self.min_distance, self.skin)

        smoothed = smooth_distance(
            self.actual_distance, allowed, dt,
            self.pull_in_time, self.pull_out_time)
        # Hard guarantee: smoothing can never push the camera into geometry.
        smoothed = min(smoothed, allowed)
        smoothed = max(self.min_distance, smoothed)
        self.actual_distance = smoothed

        self._camera_pos = Point3(
            camera_position_for_distance(
                (self._target_pos.x, self._target_pos.y,
                 self._target_pos.z),
                (view.x, view.y, view.z), smoothed))
        self.camera.set_pos(self.root, self._camera_pos)

        row = DistanceTableRow(
            frame=self.frame,
            time=self.simulated_time,
            camera_pos=(self._camera_pos.x, self._camera_pos.y,
                        self._camera_pos.z),
            target_pos=(self._target_pos.x, self._target_pos.y,
                        self._target_pos.z),
            requested_distance=requested,
            ray_hit_body=ray_hit.body if ray_hit is not None else None,
            sphere_hit_body=(sphere_hit.body
                             if sphere_hit is not None else None),
            hit_body=active_body,
            raw_allowed_distance=allowed,
            actual_distance=smoothed,
            penetrated=penetrated)
        self.table.add_row(row)
        self.log.update(self.frame, self.simulated_time,
                        active_body, requested, allowed)
        return smoothed

    # ------------------------------------------------------------- probe results

    def _entry_body_name(self, entry) -> str:
        into_node = entry.get_into_node_path()
        name = into_node.get_name()
        return name if name else into_node.node().get_type().get_name()

    def _collect_ray_hits(self, hits: list) -> None:
        queue = self._ray_queue
        queue.sort_entries()
        for entry in queue.get_entries():
            # Bring the contact point into the root space shared by the
            # target position before projecting it onto the view axis.
            point_local = entry.get_surface_point(self.ray_collider)
            point = self.ray_collider.get_relative_point(
                self.root, point_local)
            distance = self._point_to_axis_distance(point)
            hits.append(CollisionHit(
                probe=PROBE_RAY,
                body=self._entry_body_name(entry),
                distance=float(distance),
                point=(point.x, point.y, point.z)))

    def _point_to_axis_distance(self, point) -> float:
        """ Project a root-space contact point onto the target->camera axis."""
        view = self._view_dir
        return ((point.x - self._target_pos.x) * view.x
                + (point.y - self._target_pos.y) * view.y
                + (point.z - self._target_pos.z) * view.z)

    def _collect_sphere_hits(self, hits: list, view: Vec3,
                             requested: float) -> None:
        queue = self._sphere_queue
        target = (self._target_pos.x, self._target_pos.y,
                  self._target_pos.z)
        view_tuple = (view.x, view.y, view.z)
        for entry in queue.get_entries():
            solid = entry.get_into()
            if isinstance(solid, CollisionSphere):
                # Exact analytic solution: largest axis distance where the
                # camera sphere and the body sphere still clear each other.
                center_root = entry.get_into_node_path().get_relative_point(
                    self.root, solid.get_center())
                distance = sphere_axis_constraint(
                    target, view_tuple, requested, self.camera_radius,
                    (center_root.x, center_root.y, center_root.z),
                    solid.get_radius())
                if distance is None:
                    continue
            else:
                # Generic convex solid (box, capsule, polygon): use the
                # contact point's depth inside the camera sphere, which is
                # conservative along an oblique view axis but always clears
                # the overlap (get_surface_depth is not reported for every
                # solid kind).
                contact = entry.get_surface_point(self.sphere_collider)
                center = self.sphere_collider.get_pos()
                depth = self.camera_radius - (contact - center).length()
                distance = requested - max(float(depth), 0.0)
            hits.append(CollisionHit(
                probe=PROBE_SPHERE,
                body=self._entry_body_name(entry),
                distance=float(distance),
                point=None))

    def _detect_target_inside(self) -> bool:
        """ True when the target point is enclosed by a blocking body.

        A ray starting inside a closed CollisionSphere/box reports a hit at
        parametric distance zero; the same is true when an entry's interior
        point equals the ray origin.
        """
        for entry in self._ray_queue.get_entries():
            point_local = entry.get_surface_point(self.ray_collider)
            point = self.ray_collider.get_relative_point(
                self.root, point_local)
            delta = point - self._target_pos
            if delta.length_squared() <= self.skin * self.skin:
                return True
        return False

    # ------------------------------------------------------------------ events

    def _on_episode_closed(self, event) -> None:
        if self._messenger is None:
            return
        duration = 0.0
        if event.end_time is not None:
            duration = event.end_time - event.start_time
        self._messenger.send(EVENT_PENETRATION, [event, duration])
        self._messenger.send(EVENT_CLEAR, [event])

    def show_debug(self) -> None:
        """ Visualize the two probes (development helper)."""
        self.ray_collider.show()
        self.sphere_collider.show()

    def hide_debug(self) -> None:
        self.ray_collider.hide()
        self.sphere_collider.hide()
