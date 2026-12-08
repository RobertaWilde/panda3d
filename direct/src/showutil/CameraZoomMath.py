"""Pure-Python adaptive camera-zoom clipping and visibility audit.

The reported symptom is that objects disappear from a scene when the camera
is dollied out, but reappear when it is dollied back in.  The usual cause is
that the near/far clipping planes are configured once (or kept at Panda3D's
defaults) while the camera-to-scene distance changes.  Once the scene moves
past the fixed far plane it is silently culled, which looks exactly like
missing geometry or a partially loaded scene.

A fixed near plane combined with a distant far plane has a second failure
mode: the depth buffer gets very little precision near the far plane, so
coplanar surfaces flicker (z-fighting) at large zoom ratios.  Simply making
the far plane enormous makes this worse.

This module keeps both problems in one engine-independent kernel:

* :func:`compute_clip_planes` moves *both* planes with the current
  camera-to-scene distance.  The far plane always covers the complete scene
  bound, and the near plane is kept as far forward as the nearest scene
  extent allows.
* A small near floor proportional to the scene radius guarantees a bounded
  ``far / near`` ratio for every zoom level, including camera-inside-scene
  and extreme dolly distances.
* :func:`audit_visibility` compares the real (near/far) frustum against a
  reference frustum with an unbounded far plane.  It reports every object
  that should have been visible but was dropped by the clipping planes.  The
  corrected planes must produce zero missing objects on a full zoom sweep.
* :func:`legacy_center_trackball_clip_values` and
  :func:`legacy_adjust_clip_values` reproduce the old fixed-plane behaviour
  and remain available as regression witnesses and as the "current"
  performance baseline.

The module deliberately imports nothing from Panda3D.  The engine-facing
adapter lives in :mod:`showutil.CameraZoomController`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

#: Panda3D's conventional default clipping planes.
DEFAULT_NEAR = 0.1
DEFAULT_FAR = 1000.0

#: Relative tolerance used for boundary comparisons.
EPSILON = 1e-9

#: A 24-bit depth buffer starts visibly fighting when the far/near ratio
#: grows beyond roughly 1e5.  The near floor below is derived from this
#: value so that the ratio is bounded by construction.
DEFAULT_MAX_DEPTH_RATIO = 100000.0

#: Extra fraction of the scene radius used to avoid clipping an object that
#: lies exactly on the scene bound.
DEFAULT_MARGIN_RATIO = 0.001

#: Near plane scale relative to the scene radius.  This is the absolute
#: floor used when the camera is inside the scene bound.  It is 0.00002 for
#: the default ratio, which keeps even a 24-bit depth buffer stable.
DEFAULT_NEAR_SCALE = 2e-5

# Frustum relation codes.
OUTSIDE = 0
INTERSECTS = 1
INSIDE = 2


# ---------------------------------------------------------------------------
# Vector helpers (plain tuples, no engine dependency)
# ---------------------------------------------------------------------------

def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, scale: float) -> Vec3:
    return (a[0] * scale, a[1] * scale, a[2] * scale)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_length(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def normalize(v: Vec3) -> Vec3:
    """Return ``v`` normalized, or the zero tuple for a zero-length vector."""
    length_sq = v_dot(v, v)
    if length_sq <= 0.0:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / math.sqrt(length_sq)
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def distance_to_sphere_center(center: Vec3, position: Vec3) -> float:
    """Distance between two points, optimized for the one hot caller."""
    dx = center[0] - position[0]
    dy = center[1] - position[1]
    dz = center[2] - position[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _next_after(value: float, toward: float) -> float:
    """Return the next representable float after ``value`` toward ``toward``."""
    if not math.isfinite(value) or not math.isfinite(toward):
        return value
    if value == toward:
        return value
    if value == 0.0:
        return math.copysign(5e-324, toward)
    nextafter = getattr(math, "nextafter", None)
    if nextafter is not None:
        return nextafter(value, toward)
    delta = abs(value) * 2.220446049250313e-16
    return value + math.copysign(delta, toward - value)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sphere:
    """A sphere in the common coordinate space used by the camera and scene."""

    center: Vec3
    radius: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.radius) or self.radius < 0.0:
            raise ValueError("sphere radius must be finite and non-negative")

    def union(self, other: "Sphere") -> "Sphere":
        """Return a sphere that contains both operands."""
        d = distance_to_sphere_center(other.center, self.center)
        if d <= abs(self.radius - other.radius):
            if self.radius >= other.radius:
                return self
            return other
        if d <= EPSILON:
            return Sphere(self.center, max(self.radius, other.radius))
        new_radius = (d + self.radius + other.radius) * 0.5
        t = (new_radius - self.radius) / d
        center = (
            self.center[0] + (other.center[0] - self.center[0]) * t,
            self.center[1] + (other.center[1] - self.center[1]) * t,
            self.center[2] + (other.center[2] - self.center[2]) * t,
        )
        return Sphere(center, new_radius)

    def extend_by(self, other: "Sphere") -> "Sphere":
        """Alias for :meth:`union`, matching Panda3D's BoundingSphere API."""
        return self.union(other)

    @classmethod
    def from_points(cls, points: Iterable[Vec3]) -> "Sphere":
        """Build a conservative sphere that contains all supplied points."""
        points = list(points)
        if not points:
            return cls((0.0, 0.0, 0.0), 0.0)
        min_x = min(p[0] for p in points)
        min_y = min(p[1] for p in points)
        min_z = min(p[2] for p in points)
        max_x = max(p[0] for p in points)
        max_y = max(p[1] for p in points)
        max_z = max(p[2] for p in points)
        center = ((min_x + max_x) * 0.5,
                  (min_y + max_y) * 0.5,
                  (min_z + max_z) * 0.5)
        radius = max(
            math.sqrt((p[0] - center[0]) ** 2
                      + (p[1] - center[1]) ** 2
                      + (p[2] - center[2]) ** 2)
            for p in points)
        return cls(center, radius)


#: Backwards-compatible name for the scene bound.
SceneSphere = Sphere


@dataclass(frozen=True)
class SceneObject:
    """An engine-independent object proxy used by the visibility audit."""

    object_id: str
    center: Vec3
    radius: float
    visible: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.radius) or self.radius < 0.0:
            raise ValueError("object radius must be finite and non-negative")

    @property
    def sphere(self) -> Sphere:
        return Sphere(self.center, self.radius)


@dataclass(frozen=True)
class CameraPose:
    """Camera position and orientation in the scene's coordinate space."""

    position: Vec3
    forward: Vec3
    up: Vec3

    def __post_init__(self) -> None:
        forward = normalize(self.forward)
        up = normalize(self.up)
        if v_length(forward) == 0.0 or v_length(up) == 0.0:
            raise ValueError("camera forward and up vectors must be non-zero")
        object.__setattr__(self, "forward", forward)
        object.__setattr__(self, "up", up)

    def basis(self) -> Tuple[Vec3, Vec3, Vec3]:
        """Return an orthonormal ``(right, up, forward)`` camera basis."""
        forward = self.forward
        right = normalize(v_cross(forward, self.up))
        if v_length(right) <= EPSILON:
            # Degenerate up vector.  Pick a stable axis that is not parallel
            # to the view direction.
            fallback = (0.0, 0.0, 1.0)
            if abs(forward[2]) > 0.9:
                fallback = (0.0, 1.0, 0.0)
            right = normalize(v_cross(forward, fallback))
        up = normalize(v_cross(right, forward))
        return right, up, forward

    @property
    def right(self) -> Vec3:
        return self.basis()[0]

    @property
    def screen_up(self) -> Vec3:
        return self.basis()[1]


@dataclass(frozen=True)
class ClipPlanes:
    """The clipping state computed for one camera/scene/zoom configuration."""

    near: float
    far: float
    distance: float = 0.0
    radius: float = 0.0
    scene_near: float = 0.0
    scene_far: float = 0.0
    near_floor: float = 0.0
    max_depth_ratio: float = DEFAULT_MAX_DEPTH_RATIO
    near_limited: bool = False

    @property
    def ratio(self) -> float:
        if self.near <= 0.0:
            return float("inf")
        return self.far / self.near

    @property
    def valid(self) -> bool:
        return (math.isfinite(self.near) and math.isfinite(self.far)
                and self.near > 0.0 and self.far > self.near)

    @property
    def depth_safe(self) -> bool:
        return self.ratio <= self.max_depth_ratio + EPSILON

    def depth_resolution_at(self, distance: float,
                            depth_bits: int = 24) -> float:
        """Return the approximate world-space z resolution at ``distance``.

        This is the standard perspective depth-buffer derivative.  At the far
        plane the relative error is approximately
        ``(far - near) / (near * 2^bits)``.  A value larger than the distance
        between coplanar surfaces is what produces visible z-fighting.
        """
        if depth_bits <= 0 or self.near <= 0.0 or self.far <= self.near:
            return float("inf")
        z = _clamp(distance, self.near, self.far)
        return ((self.far - self.near) / (self.far * self.near)
                * z * z / float(1 << depth_bits))

    def copy(self, **changes) -> "ClipPlanes":
        values = {
            "near": self.near,
            "far": self.far,
            "distance": self.distance,
            "radius": self.radius,
            "scene_near": self.scene_near,
            "scene_far": self.scene_far,
            "near_floor": self.near_floor,
            "max_depth_ratio": self.max_depth_ratio,
            "near_limited": self.near_limited,
        }
        values.update(changes)
        return ClipPlanes(**values)


@dataclass(frozen=True)
class VisibilityMiss:
    """One object that the reference frustum expected but the real one clipped."""

    object_id: str
    reason: str
    nearest_distance: float = 0.0


@dataclass(frozen=True)
class VisibilityReport:
    """Result of :func:`audit_visibility`."""

    expected_count: int
    visible_count: int
    missing: Tuple[VisibilityMiss, ...] = ()
    clip: Optional[ClipPlanes] = None
    frame: Optional[int] = None

    @property
    def missing_count(self) -> int:
        return len(self.missing)

    @property
    def complete(self) -> bool:
        return not self.missing


class ClipFrustum:
    """A perspective frustum with inward-facing plane equations.

    Plane equations use ``dot(normal, point) + d >= 0`` for the inside half
    space.  An infinite far plane is represented by omitting the far plane.
    """

    __slots__ = (
        "camera", "hfov", "vfov", "near", "far", "planes", "has_far",
    )

    def __init__(self, camera: CameraPose, hfov_deg: float,
                 vfov_deg: Optional[float], near: float,
                 far: float = float("inf")) -> None:
        if not math.isfinite(hfov_deg) or hfov_deg <= 0.0:
            raise ValueError("horizontal field of view must be positive")
        if vfov_deg is None:
            vfov_deg = hfov_deg
        if not math.isfinite(vfov_deg) or vfov_deg <= 0.0:
            raise ValueError("vertical field of view must be positive")
        if not math.isfinite(near) or near <= 0.0:
            raise ValueError("near plane must be positive")
        if far <= near:
            raise ValueError("far plane must be beyond the near plane")

        self.camera = camera
        self.hfov = hfov_deg
        self.vfov = vfov_deg
        self.near = near
        self.far = far
        self.has_far = math.isfinite(far)

        right, up, forward = camera.basis()
        tan_h = math.tan(math.radians(_clamp(hfov_deg, 1e-6, 179.999)))
        tan_v = math.tan(math.radians(_clamp(vfov_deg, 1e-6, 179.999)))
        pos = camera.position

        def plane(normal: Vec3, point: Vec3) -> Tuple[Vec3, float]:
            normal = normalize(normal)
            return normal, -v_dot(normal, point)

        planes = [
            plane(forward, v_add(pos, v_scale(forward, near))),
            plane(normalize(v_add(v_scale(forward, tan_h),
                                  v_scale(right, -1.0))), pos),
            plane(normalize(v_add(v_scale(forward, tan_h), right)), pos),
            plane(normalize(v_add(v_scale(forward, tan_v),
                                  v_scale(up, -1.0))), pos),
            plane(normalize(v_add(v_scale(forward, tan_v), up)), pos),
        ]
        if self.has_far:
            planes.append(plane(v_scale(forward, -1.0),
                                v_add(pos, v_scale(forward, far))))
        self.planes = tuple(planes)

    def sphere_relation(self, center: Vec3, radius: float) -> int:
        """Return ``OUTSIDE``, ``INTERSECTS`` or ``INSIDE`` for a sphere."""
        if radius < 0.0:
            raise ValueError("sphere radius must be non-negative")
        fully_inside = True
        for normal, d in self.planes:
            distance = v_dot(normal, center) + d
            if distance < -radius:
                return OUTSIDE
            if distance < radius:
                fully_inside = False
        return INSIDE if fully_inside else INTERSECTS

    def intersects_sphere(self, center: Vec3, radius: float) -> bool:
        return self.sphere_relation(center, radius) != OUTSIDE

    def contains_sphere(self, center: Vec3, radius: float) -> bool:
        return self.sphere_relation(center, radius) == INSIDE

    def contains_point(self, point: Vec3) -> bool:
        for normal, d in self.planes:
            if v_dot(normal, point) + d < 0.0:
                return False
        return True

    def miss_reason(self, center: Vec3, radius: float) -> Optional[str]:
        """Return the first plane that rejects the sphere, or ``None``."""
        right, up, forward = self.camera.basis()
        pos = self.camera.position
        axial = v_dot(forward, v_sub(center, pos))
        near = self.near
        far = self.far
        if axial + radius < near:
            return "near"
        if math.isfinite(far) and axial - radius > far:
            return "far"
        for normal, d in self.planes:
            if v_dot(normal, center) + d < -radius:
                return "side"
        return None


# ---------------------------------------------------------------------------
# Clip-plane computation
# ---------------------------------------------------------------------------

def _near_floor(radius: float, min_near: float,
                max_depth_ratio: float) -> float:
    """Smallest near plane that keeps ``far / near`` bounded."""
    if max_depth_ratio <= 1.0 or not math.isfinite(max_depth_ratio):
        return max(min_near, 0.0)
    # With a camera inside the sphere far <= 2 * radius.  Using
    # 2*radius/(ratio-1) makes the resulting ratio exactly <= ratio at that
    # worst case.
    ratio_floor = 2.0 * radius / (max_depth_ratio - 1.0)
    return max(min_near, ratio_floor)


def compute_clip_values(position: Vec3, scene: Sphere,
                        min_near: float = DEFAULT_NEAR,
                        min_far: float = 1.0,
                        margin_ratio: float = DEFAULT_MARGIN_RATIO,
                        max_depth_ratio: float = DEFAULT_MAX_DEPTH_RATIO
                        ) -> Tuple[float, float, float, float, float, float, bool]:
    """Compute adaptive near/far values without allocating a result object.

    Returns ``(near, far, scene_near, scene_far, near_floor, distance,
    near_limited)``.  This is the per-frame hot path used by the controller.
    """
    radius = max(scene.radius, EPSILON)
    distance = distance_to_sphere_center(scene.center, position)
    margin = radius * max(margin_ratio, 0.0)

    scene_near = max(0.0, distance - radius - margin)
    scene_far = distance + radius + margin
    near_floor = _near_floor(radius, min_near, max_depth_ratio)
    far = max(min_far, scene_far)

    near = max(near_floor, scene_near, far / max_depth_ratio)
    near_limited = near > scene_near + EPSILON and scene_near > 0.0

    # Guard against a degenerate user-supplied minimum far plane.
    if far <= near:
        far = _next_after(near, float("inf"))
    return (near, far, scene_near, scene_far, near_floor, distance,
            near_limited)


def compute_clip_planes(camera: CameraPose, scene: Sphere,
                        hfov_deg: float = 90.0,
                        vfov_deg: Optional[float] = None,
                        min_near: float = DEFAULT_NEAR,
                        min_far: float = 1.0,
                        margin_ratio: float = DEFAULT_MARGIN_RATIO,
                        max_depth_ratio: float = DEFAULT_MAX_DEPTH_RATIO
                        ) -> ClipPlanes:
    """Return adaptive clipping planes for the current zoom level.

    ``hfov_deg``/``vfov_deg`` are accepted to make the result self-describing
    for the frustum audit; the sphere-bound clip distance itself is
    independent of field of view.
    """
    values = compute_clip_values(
        camera.position, scene, min_near, min_far, margin_ratio,
        max_depth_ratio)
    near, far, scene_near, scene_far, near_floor, distance, limited = values
    return ClipPlanes(
        near=near, far=far, distance=distance, radius=scene.radius,
        scene_near=scene_near, scene_far=scene_far,
        near_floor=near_floor, max_depth_ratio=max_depth_ratio,
        near_limited=limited)


def legacy_clip_values(position: Vec3, scene: Sphere,
                       default_near: float = DEFAULT_NEAR,
                       default_far: float = DEFAULT_FAR
                       ) -> Tuple[float, float, float, float, float, float, bool]:
    """Fixed-plane behaviour that reproduces the disappearing-scene bug.

    Kept as the "current" (pre-fix) baseline for the performance gate.  It
    performs the same distance query as the corrected kernel but never moves
    the planes, so zooming out eventually pushes geometry past ``far``.
    """
    distance = distance_to_sphere_center(scene.center, position)
    scene_near = max(0.0, distance - scene.radius)
    scene_far = distance + scene.radius
    return (max(default_near, EPSILON), default_far, scene_near, scene_far,
            default_near, distance, False)


def legacy_center_trackball_clip_values(distance: float, radius: float,
                                        fov_deg: float,
                                        default_near: float = DEFAULT_NEAR,
                                        default_far: float = DEFAULT_FAR
                                        ) -> Tuple[float, float]:
    """Reproduce WindowFramework::center_trackball()'s one-shot clip setup.

    For wide FOVs ``distance - radius`` can be negative, which produces a
    negative near plane in the old code.  For narrow FOVs the far plane is
    sized only for the initial viewing distance, so later dolly-out moves
    the scene beyond it.
    """
    if radius <= 0.0:
        ideal_distance = 0.0
    else:
        half_fov = math.radians(max(fov_deg, 1e-6) * 0.5)
        ideal_distance = radius / max(math.tan(half_fov), 1e-6)

    ideal_far = ideal_distance + radius * 1.5
    far = max(default_far, ideal_far)
    ideal_near = ideal_distance - radius
    near = min(default_near, ideal_near)
    return near, far


def legacy_adjust_clip_values(position: Vec3, scene: Sphere,
                              default_near: float = DEFAULT_NEAR,
                              default_far: float = DEFAULT_FAR
                              ) -> Tuple[float, float]:
    """Reproduce pview's per-frame clip adjustment (the old baseline).

    It moves the far plane with distance, but keeps the near plane tied
    solely to a fixed default.  At large zoom ratios this leaves almost all
    depth precision near the camera and causes far-surface z-fighting.
    """
    distance = distance_to_sphere_center(scene.center, position)
    min_distance = 0.001 * max(scene.radius, EPSILON)
    ideal_far = distance + scene.radius * 1.5
    far = max(default_far, ideal_far)
    ideal_near = max(min_distance * 10.0, distance - scene.radius)
    near = min(default_near, ideal_near)
    return near, far


# ---------------------------------------------------------------------------
# Visibility audit
# ---------------------------------------------------------------------------

def audit_visibility(objects: Sequence[SceneObject], camera: CameraPose,
                     hfov_deg: float = 90.0,
                     vfov_deg: Optional[float] = None,
                     clip: Optional[ClipPlanes] = None,
                     expected_near: Optional[float] = None,
                     frame: Optional[int] = None) -> VisibilityReport:
    """Audit a zoom frame against the expected visible range.

    The reference frustum has an unbounded far plane, so every object
    intersecting the camera's field of view is expected to be drawn.  The
    real frustum uses ``clip``.  Any object present in the reference but
    absent from the real frustum is reported as a missing draw.

    ``expected_near`` defaults to the clip's scale-aware near floor.  Objects
    closer than the camera's own scale-aware near floor are not expected to
    be drawn; this is the same convention Panda3D uses for its near plane.
    """
    if clip is None:
        scene = Sphere.from_points(obj.center for obj in objects)
        clip = compute_clip_planes(camera, scene, hfov_deg, vfov_deg)
    near = expected_near
    if near is None:
        near = clip.near_floor if clip.near_floor > 0.0 else clip.near
    near = max(float(near), EPSILON)

    expected = ClipFrustum(camera, hfov_deg, vfov_deg, near,
                           float("inf"))
    actual = ClipFrustum(camera, hfov_deg, vfov_deg, clip.near, clip.far)

    expected_count = 0
    visible_count = 0
    missing: List[VisibilityMiss] = []
    for obj in objects:
        if not obj.visible:
            continue
        if not expected.intersects_sphere(obj.center, obj.radius):
            continue
        expected_count += 1
        if actual.intersects_sphere(obj.center, obj.radius):
            visible_count += 1
            continue
        reason = actual.miss_reason(obj.center, obj.radius) or "unknown"
        _, _, forward = camera.basis()
        axial = v_dot(forward, v_sub(obj.center, camera.position))
        missing.append(VisibilityMiss(
            object_id=obj.object_id, reason=reason,
            nearest_distance=max(0.0, axial - obj.radius)))

    return VisibilityReport(
        expected_count=expected_count,
        visible_count=visible_count,
        missing=tuple(missing),
        clip=clip,
        frame=frame)


def audit_clip_values(objects: Sequence[SceneObject], camera: CameraPose,
                      scenario: Sphere,
                      hfov_deg: float = 90.0,
                      vfov_deg: Optional[float] = None,
                      clip_values: Optional[Sequence[float]] = None,
                      frame: Optional[int] = None) -> VisibilityReport:
    """Convenience wrapper for callers that already have raw clip values."""
    if clip_values is None:
        clip = compute_clip_planes(camera, scenario, hfov_deg, vfov_deg)
    else:
        near, far, scene_near, scene_far, near_floor, distance, limited = \
            clip_values
        clip = ClipPlanes(
            near=near, far=far, distance=distance, radius=scenario.radius,
            scene_near=scene_near, scene_far=scene_far,
            near_floor=near_floor, near_limited=limited)
    return audit_visibility(objects, camera, hfov_deg, vfov_deg, clip,
                            frame=frame)


# ---------------------------------------------------------------------------
# Caching controller (pure math)
# ---------------------------------------------------------------------------

class ZoomClipController:
    """Per-frame O(1) clip calculator with a cached last result.

    The controller is intentionally engine-free.  It can be used directly
    in tests, tools and headless simulations; the Panda3D adapter delegates
    to it.  The cache makes idle frames effectively free while still
    recalculating every time the camera or lens actually moves.
    """

    __slots__ = (
        "scene", "min_near", "min_far", "margin_ratio", "max_depth_ratio",
        "_last_key", "_last_clip", "update_count",
    )

    def __init__(self, scene: Sphere,
                 min_near: float = DEFAULT_NEAR,
                 min_far: float = 1.0,
                 margin_ratio: float = DEFAULT_MARGIN_RATIO,
                 max_depth_ratio: float = DEFAULT_MAX_DEPTH_RATIO) -> None:
        self.scene = scene
        self.min_near = min_near
        self.min_far = min_far
        self.margin_ratio = margin_ratio
        self.max_depth_ratio = max_depth_ratio
        self._last_key = None
        self._last_clip: Optional[ClipPlanes] = None
        self.update_count = 0

    def set_scene(self, scene: Sphere, invalidate: bool = True) -> None:
        self.scene = scene
        if invalidate:
            self._last_key = None
            self._last_clip = None

    def invalidate(self) -> None:
        self._last_key = None
        self._last_clip = None

    def update(self, camera: CameraPose, hfov_deg: float = 90.0,
               vfov_deg: Optional[float] = None) -> ClipPlanes:
        key = (camera.position, camera.forward, camera.up,
               hfov_deg, vfov_deg)
        if self._last_key == key and self._last_clip is not None:
            return self._last_clip
        clip = compute_clip_planes(
            camera, self.scene, hfov_deg, vfov_deg, self.min_near,
            self.min_far, self.margin_ratio, self.max_depth_ratio)
        self._last_key = key
        self._last_clip = clip
        self.update_count += 1
        return clip

    update_planes = update

    def audit(self, objects: Sequence[SceneObject], camera: CameraPose,
              hfov_deg: float = 90.0,
              vfov_deg: Optional[float] = None,
              frame: Optional[int] = None) -> VisibilityReport:
        clip = self.update(camera, hfov_deg, vfov_deg)
        return audit_visibility(objects, camera, hfov_deg, vfov_deg,
                                clip, frame=frame)


#: Backwards-compatible alias.
CameraZoomMath = ZoomClipController


def build_zoom_sweep(distances: Sequence[float],
                     target: Vec3 = (0.0, 0.0, 0.0),
                     forward: Vec3 = (0.0, 1.0, 0.0),
                     up: Vec3 = (0.0, 0.0, 1.0)) -> List[CameraPose]:
    """Build camera poses at the requested distances from ``target``.

    Positive distances place the camera behind the target along ``-forward``
    and look back toward it, which is the standard third-person dolly.
    """
    poses = []
    f = normalize(forward)
    for distance in distances:
        if distance < 0.0:
            raise ValueError("zoom distance must be non-negative")
        pose = (
            target[0] - f[0] * distance,
            target[1] - f[1] * distance,
            target[2] - f[2] * distance,
        )
        poses.append(CameraPose(pose, f, up))
    return poses
