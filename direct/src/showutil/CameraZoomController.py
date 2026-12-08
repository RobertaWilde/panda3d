"""Panda3D integration for adaptive camera-zoom clipping.

This connects the engine-independent kernel in
:mod:`showutil.CameraZoomMath` to a real :class:`panda3d.core.Camera`:

* :meth:`CameraZoomController.update` reads the camera's current position and
  orientation, computes the adaptive near/far planes, and applies them to the
  camera lens only when they actually changed;
* :meth:`CameraZoomController.capture_scene_bounds` caches the complete scene
  bounding sphere once, so the per-frame cost is O(1) and independent of the
  number of objects in the scene;
* :meth:`CameraZoomController.start` installs a Panda3D task that keeps the
  clip planes correct while the user dollies or changes FOV;
* :meth:`CameraZoomController.audit` checks the current scene against the
  expected visible range and exposes the same zero-miss report used by the
  headless tests.

Typical usage::

    from showutil.CameraZoomController import CameraZoomController

    zoom = CameraZoomController(camera=base.cam,
                                scene_root=base.render)
    zoom.start()

The controller can also be driven manually from an existing update task, or
used with a custom scene-bound sphere for a streamed/out-of-core world.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from panda3d.core import (
    BoundingSphere,
    GeomNode,
    LPoint3,
    NodePath,
)

from showutil.CameraZoomMath import (
    DEFAULT_MARGIN_RATIO,
    DEFAULT_MAX_DEPTH_RATIO,
    DEFAULT_NEAR,
    CameraPose,
    ClipPlanes,
    SceneObject,
    Sphere,
    VisibilityReport,
    ZoomClipController,
    audit_visibility,
)

#: Messenger event emitted when the adaptive planes are applied.
EVENT_CLIP_UPDATED = "camera-zoom-clip-updated"

#: Default task name; can be overridden when several controllers coexist.
DEFAULT_TASK_NAME = "camera-zoom-clip-update"


def _to_tuple(vec) -> Tuple[float, float, float]:
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _sphere_from_bounding_volume(volume) -> Optional[Sphere]:
    """Convert a Panda3D bounding volume to our engine-free sphere."""
    if volume is None:
        return None
    if volume.is_empty() or volume.is_infinite():
        return None
    center = volume.get_approx_center()
    sphere = BoundingSphere(LPoint3(center), 0.0)
    if not sphere.extend_by(volume):
        return None
    return Sphere(_to_tuple(sphere.get_center()),
                  float(sphere.get_radius()))


class CameraZoomController:
    """Keep camera clip planes and visible range in sync with zoom."""

    __slots__ = (
        "_camera_np", "_camera", "_lens", "_root", "_scene_np",
        "_scene", "_math", "_task_mgr", "_task", "_task_name",
        "_apply", "_apply_epsilon", "_frame", "_last_clip",
        "_last_applied", "_recompute_bounds", "_missing_count",
        "_last_report",
    )

    def __init__(self,
                 camera: NodePath,
                 scene_root: Optional[NodePath] = None,
                 lens=None,
                 scene: Optional[Sphere] = None,
                 min_near: float = DEFAULT_NEAR,
                 min_far: float = 1.0,
                 margin_ratio: float = DEFAULT_MARGIN_RATIO,
                 max_depth_ratio: float = DEFAULT_MAX_DEPTH_RATIO,
                 task_mgr=None,
                 task_name: str = DEFAULT_TASK_NAME,
                 apply: bool = True,
                 apply_epsilon: float = 1e-6):
        """Create a controller for ``camera``.

        ``scene_root`` supplies the complete scene bound.  It defaults to
        ``render`` when available.  ``scene`` can be passed explicitly for
        tests or for worlds whose bounds are maintained by a streaming
        manager.  ``lens`` defaults to the camera's first lens.
        """
        self._camera_np = NodePath(camera)
        self._camera = self._camera_np.node()
        self._lens = lens if lens is not None else self._camera.get_lens(0)
        if scene_root is None:
            scene_root = self._camera_np.get_top()
        self._scene_np = NodePath(scene_root)
        self._root = self._scene_np

        self._apply = bool(apply)
        self._apply_epsilon = float(apply_epsilon)
        self._frame = 0
        self._last_clip: Optional[ClipPlanes] = None
        self._last_applied: Optional[Tuple[float, float]] = None
        self._recompute_bounds = scene is None
        self._missing_count = 0
        self._last_report: Optional[VisibilityReport] = None

        self._task_mgr = task_mgr
        self._task = None
        self._task_name = task_name

        if scene is None:
            scene = self.capture_scene_bounds()
        if scene is None:
            scene = Sphere((0.0, 0.0, 0.0), 0.0)
        self._scene = scene
        self._math = ZoomClipController(
            scene, min_near=min_near, min_far=min_far,
            margin_ratio=margin_ratio, max_depth_ratio=max_depth_ratio)

    # -- properties ---------------------------------------------------------

    @property
    def camera(self) -> NodePath:
        return self._camera_np

    @property
    def lens(self):
        return self._lens

    @property
    def scene(self) -> Sphere:
        return self._scene

    @property
    def last_clip(self) -> Optional[ClipPlanes]:
        return self._last_clip

    @property
    def last_report(self) -> Optional[VisibilityReport]:
        return self._last_report

    @property
    def missing_count(self) -> int:
        return self._missing_count

    # -- scene bounds -------------------------------------------------------

    def set_scene(self, scene: Sphere, recompute: bool = False) -> None:
        self._scene = scene
        self._recompute_bounds = bool(recompute)
        self._math.set_scene(scene)

    def invalidate_scene(self) -> None:
        """Mark cached bounds stale; the next update re-reads the scene."""
        self._recompute_bounds = True
        self._math.invalidate()

    def capture_scene_bounds(self) -> Optional[Sphere]:
        """Read and cache the bounding sphere of the configured scene."""
        if self._scene_np.is_empty():
            return None
        volume = self._scene_np.get_bounds()
        sphere = _sphere_from_bounding_volume(volume)
        if sphere is None:
            return None

        # get_bounds() is expressed in the scene node's own space.  Move it
        # into the controller's root space so it matches camera.get_mat(root).
        if self._scene_np != self._root:
            try:
                mat = self._scene_np.get_transform(self._root).get_mat()
                xformed = BoundingSphere(LPoint3(sphere.center), sphere.radius)
                xformed.xform(mat)
                sphere = Sphere(_to_tuple(xformed.get_center()),
                                float(xformed.get_radius()))
            except AssertionError:
                pass
        return sphere

    def collect_scene_objects(self,
                              node_paths: Iterable[NodePath]
                              ) -> List[SceneObject]:
        """Convert node paths to sphere proxies for the visibility audit."""
        objects: List[SceneObject] = []
        for index, node_path in enumerate(node_paths):
            np = NodePath(node_path)
            if np.is_empty():
                continue
            sphere = _sphere_from_bounding_volume(np.get_bounds())
            if sphere is None:
                continue
            if np != self._root:
                try:
                    mat = np.get_transform(self._root).get_mat()
                    transformed = BoundingSphere(
                        LPoint3(sphere.center), sphere.radius)
                    transformed.xform(mat)
                    sphere = Sphere(_to_tuple(transformed.get_center()),
                                    float(transformed.get_radius()))
                except AssertionError:
                    pass
            objects.append(SceneObject(
                object_id=np.get_name() or f"object-{index}",
                center=sphere.center, radius=sphere.radius,
                visible=not bool(np.get_tag("camera-zoom-hidden"))))
        return objects

    # -- per-frame update ---------------------------------------------------

    def _camera_pose(self) -> CameraPose:
        mat = self._camera_np.get_mat(self._root)
        position = _to_tuple(mat.get_row3(3))
        forward = _to_tuple(mat.get_row3(1))
        up = _to_tuple(mat.get_row3(2))
        return CameraPose(position, forward, up)

    def update(self, frame: Optional[int] = None, force: bool = False
               ) -> Optional[ClipPlanes]:
        """Update the camera's near/far planes for the current zoom level.

        Returns the applied clip state, or ``None`` when the scene has no
        finite bounding volume yet.  The call is O(1) and does not walk the
        scene graph.
        """
        if self._recompute_bounds:
            scene = self.capture_scene_bounds()
            if scene is None:
                return None
            self._scene = scene
            self._math.set_scene(scene, invalidate=True)
            self._recompute_bounds = False

        pose = self._camera_pose()
        fov = self._lens.get_fov()
        hfov = float(fov[0])
        vfov = float(fov[1])
        clip = self._math.update(pose, hfov, vfov)
        self._last_clip = clip

        if self._apply and clip.valid:
            if (force or self._last_applied is None
                    or abs(clip.near - self._last_applied[0]) > self._apply_epsilon
                    or abs(clip.far - self._last_applied[1]) > self._apply_epsilon):
                self._lens.set_near_far(clip.near, clip.far)
                self._last_applied = (clip.near, clip.far)

        self._frame += 1
        if frame is not None:
            self._frame = int(frame)
        return clip

    # -- task integration ---------------------------------------------------

    def start(self) -> "CameraZoomController":
        """Install a Panda3D task that updates the planes every frame."""
        if self._task is not None:
            return self
        if self._task_mgr is None:
            from direct.task.TaskManagerGlobal import taskMgr
            self._task_mgr = taskMgr
        self._task = self._task_mgr.add(self._update_task,
                                        self._task_name)
        return self

    def stop(self) -> None:
        if self._task is not None:
            self._task.remove()
            self._task = None

    def _update_task(self, task):
        from direct.task import Task
        self.update()
        return Task.cont

    # -- audit --------------------------------------------------------------

    def audit(self, objects: Optional[Sequence[SceneObject]] = None,
              node_paths: Optional[Iterable[NodePath]] = None,
              frame: Optional[int] = None) -> Optional[VisibilityReport]:
        """Audit the current view against expected visible range."""
        clip = self._last_clip
        if clip is None:
            clip = self.update(force=False)
        if clip is None:
            return None

        if objects is None:
            if node_paths is None:
                node_paths = [child for child in self._scene_np.get_children()
                              if not child.is_empty()
                              and child.node().is_of_type(GeomNode.get_class_type())]
            objects = self.collect_scene_objects(node_paths)

        pose = self._camera_pose()
        fov = self._lens.get_fov()
        report = audit_visibility(
            objects, pose, float(fov[0]), float(fov[1]), clip,
            frame=self._frame if frame is None else frame)
        self._last_report = report
        self._missing_count = report.missing_count
        return report

    def __repr__(self) -> str:
        if self._last_clip is not None:
            return (f"CameraZoomController(near={self._last_clip.near:.6g}, "
                    f"far={self._last_clip.far:.6g}, "
                    f"ratio={self._last_clip.ratio:.6g})")
        return "CameraZoomController(uninitialized)"
