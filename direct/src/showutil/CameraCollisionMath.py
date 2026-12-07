""" Pure-Python math core for third-person camera collision avoidance.

This module deliberately imports nothing from Panda3D: every geometric
operation works on plain tuples ``(x, y, z)`` so the avoidance logic can be
unit-tested and benchmarked without a graphics context.  The Panda3D facing
:mod:`direct.showutil.CameraCollision` module feeds collision results into
:func:`resolve_raw_distance`, which is the single source of truth for the
"probe -> constrained distance -> smoothed distance" pipeline.

Pipeline per frame:

1. A ray is cast from the camera target along the view direction.  Any hit
   defines the maximum *ray distance* the camera may use.
2. A sphere, centered on the would-be camera position and with
   ``camera_radius``, is tested against every collision body.  Sphere hits
   shrink the allowed distance further and catch glancing geometry that a
   zero-width ray would miss.
3. If the target itself is inside a body the camera can never get a clear
   line of sight; the distance collapses to the minimum (the camera hugs the
   target instead of hiding inside the wall).
4. The resulting raw distance is smoothed: pull-in is effectively instant so
   the camera never enters geometry, pull-out is rate limited so the camera
   eases back instead of popping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections import deque
from typing import Deque, Iterable, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

#: Tunable defaults, kept as module constants so they are easy to override.
DEFAULT_CAMERA_RADIUS = 0.35
DEFAULT_MIN_DISTANCE = 0.5
DEFAULT_SKIN = 0.05
DEFAULT_PULL_IN_TIME = 0.0
DEFAULT_PULL_OUT_TIME = 0.18
DEFAULT_LOG_CAPACITY = 256
DEFAULT_TABLE_CAPACITY = 120

# Probe kinds recorded on :class:`CollisionHit`.
PROBE_RAY = "ray"
PROBE_SPHERE = "sphere"


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vdot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vlen_sq(a: Vec3) -> float:
    return _vdot(a, a)


def ray_sphere_hit(origin: Vec3, direction: Vec3,
                   center: Vec3, radius: float) -> Optional[float]:
    """ Return the parametric distance of the first ray/sphere intersection.

    Returns ``None`` when the ray misses or only hits behind the origin.  A
    ray starting inside the sphere returns ``0.0`` (immediate hit).
    """
    ox = origin[0] - center[0]
    oy = origin[1] - center[1]
    oz = origin[2] - center[2]
    b_coeff = ox * direction[0] + oy * direction[1] + oz * direction[2]
    c_coeff = ox * ox + oy * oy + oz * oz - radius * radius
    if c_coeff <= 0.0:
        return 0.0
    disc = b_coeff * b_coeff - c_coeff
    if disc < 0.0:
        return None
    root = -b_coeff - math.sqrt(disc)
    if root < 0.0:
        root = -b_coeff + disc ** 0.5
        if root < 0.0:
            return None
    return root


def sphere_sphere_clearance(center_a: Vec3, radius_a: float,
                            center_b: Vec3, radius_b: float) -> float:
    """ Distance along the centers at which sphere *a* and sphere *b* touch.

    Negative values mean the spheres already overlap.
    """
    delta = _vsub(center_a, center_b)
    return _vlen_sq(delta) ** 0.5 - radius_a - radius_b


def sphere_axis_constraint(target: Vec3, view: Vec3, requested: float,
                           camera_radius: float,
                           center: Vec3, radius: float) -> Optional[float]:
    """ Camera-target axis distance where the camera sphere clears ``center``.

    The camera center is constrained to the line
    ``target + view * distance`` with the view direction normalized.  Moving
    the camera along that axis, the closest center-to-center distance equals
    ``sqrt(perpendicular^2 + (axis_gap)^2)``; solving
    ``distance == camera_radius + body_radius`` gives the largest axis
    distance that still keeps the two spheres apart.  Returns ``None`` when
    the two spheres do not overlap at the requested distance.
    """
    dx = center[0] - target[0]
    dy = center[1] - target[1]
    dz = center[2] - target[2]
    parallel = dx * view[0] + dy * view[1] + dz * view[2]
    perp_sq = max(dx * dx + dy * dy + dz * dz - parallel * parallel, 0.0)
    touch = camera_radius + radius
    inside_sq = touch * touch - perp_sq
    if inside_sq < 0.0:
        # Even at the closest approach on this axis the spheres never touch.
        return None
    constrained = parallel - math.sqrt(inside_sq)
    if constrained >= requested:
        return None
    return constrained


@dataclass(slots=True)
class CollisionHit:
    """ One probe result, in the frame's camera-target coordinate system.

    ``distance`` is measured along the (normalized) view direction from the
    camera target, not as a Euclidean distance from the camera node.
    """

    probe: str
    body: str
    distance: float
    point: Optional[Vec3] = None


@dataclass(slots=True)
class DistanceTableRow:
    """ One row of the per-frame ``camera / target distance / hit body /
    actual distance`` table required by the camera-collision design."""

    frame: int
    time: float
    camera_pos: Vec3
    target_pos: Vec3
    requested_distance: float
    ray_hit_body: Optional[str]
    sphere_hit_body: Optional[str]
    hit_body: Optional[str]
    raw_allowed_distance: float
    actual_distance: float
    penetrated: bool


@dataclass(slots=True)
class PenetrationEvent:
    """ A contiguous interval in which the camera was blocked by geometry."""

    start_frame: int
    start_time: float
    end_frame: Optional[int] = None
    end_time: Optional[float] = None
    body: str = ""
    requested_distance: float = 0.0
    min_allowed_distance: float = float("inf")
    frames: int = 0


class CameraDistanceTable:
    """ Ring buffer of :class:`DistanceTableRow` instances, one per frame.

    The table is rewritten every frame through :meth:`add_row`; the most
    recent row is always available as ``rows[-1]`` and :attr:`latest`.
    """

    def __init__(self, capacity: int = DEFAULT_TABLE_CAPACITY):
        if capacity < 1:
            raise ValueError("table capacity must be positive")
        self._rows: Deque[DistanceTableRow] = deque(maxlen=capacity)

    @property
    def rows(self) -> Sequence[DistanceTableRow]:
        return self._rows

    @property
    def latest(self) -> Optional[DistanceTableRow]:
        return self._rows[-1] if self._rows else None

    def add_row(self, row: DistanceTableRow) -> None:
        self._rows.append(row)

    def clear(self) -> None:
        self._rows.clear()

    def format_text(self, max_rows: int = 12) -> str:
        """ Render the tail of the table as aligned plain text for HUD/debug."""
        header = (
            "frame  requested   raw     actual  ray-hit        "
            "sphere-hit     active-hit"
        )
        lines = [header]
        for row in list(self._rows)[-max_rows:]:
            lines.append(
                f"{row.frame:5d}  {row.requested_distance:9.3f}  "
                f"{row.raw_allowed_distance:6.3f}  {row.actual_distance:6.3f}  "
                f"{str(row.ray_hit_body):<13}  "
                f"{str(row.sphere_hit_body):<13}  {str(row.hit_body):<13}"
            )
        return "\n".join(lines)


class PenetrationLog:
    """ Records contiguous camera-penetration episodes.

    A new episode starts on the first frame a hit constrains the camera and
    ends on the first frame without a hit.  An optional ``callback`` is
    invoked with the finished :class:`PenetrationEvent`.  The log itself is a
    bounded ring buffer so a long session cannot grow it without limit.
    """

    def __init__(self, capacity: int = DEFAULT_LOG_CAPACITY, callback=None):
        if capacity < 1:
            raise ValueError("log capacity must be positive")
        self._events: Deque[PenetrationEvent] = deque(maxlen=capacity)
        self._active: Optional[PenetrationEvent] = None
        self._callback = callback

    @property
    def events(self) -> Sequence[PenetrationEvent]:
        return self._events

    @property
    def active_event(self) -> Optional[PenetrationEvent]:
        return self._active

    def update(self, frame: int, time: float, hit_body: Optional[str],
               requested_distance: float, allowed_distance: float) -> None:
        """ Feed one frame of collision state into the state machine."""
        if hit_body is not None:
            if self._active is None:
                self._active = PenetrationEvent(
                    start_frame=frame, start_time=time, body=hit_body,
                    requested_distance=requested_distance,
                    min_allowed_distance=allowed_distance, frames=1)
            else:
                event = self._active
                event.frames += 1
                if allowed_distance < event.min_allowed_distance:
                    event.min_allowed_distance = allowed_distance
                # Track whichever body currently constrains the camera the
                # most; the episode is one contiguous blocked interval even
                # when overlapping bodies hand off between frames.
                if hit_body:
                    event.body = hit_body
        elif self._active is not None:
            self._finish(frame, time)

    def _finish(self, frame: int, time: float) -> None:
        event = self._active
        assert event is not None
        event.end_frame = frame
        event.end_time = time
        self._events.append(event)
        self._active = None
        if self._callback is not None:
            self._callback(event)

    def flush(self, frame: int, time: float) -> None:
        """ Close any still-open episode, e.g. on shutdown."""
        if self._active is not None:
            self._finish(frame, time)

    def clear(self) -> None:
        self._events.clear()
        self._active = None


def select_ray_hit(hits: Iterable[CollisionHit]) -> Optional[CollisionHit]:
    """ Return the nearest hit produced by the ray probe, if any."""
    best: Optional[CollisionHit] = None
    for hit in hits:
        if hit.probe != PROBE_RAY:
            continue
        if best is None or hit.distance < best.distance:
            best = hit
    return best


def select_sphere_hit(hits: Iterable[CollisionHit]) -> Optional[CollisionHit]:
    """ Return the most restrictive hit produced by the sphere probe."""
    best: Optional[CollisionHit] = None
    for hit in hits:
        if hit.probe != PROBE_SPHERE:
            continue
        if best is None or hit.distance < best.distance:
            best = hit
    return best


def resolve_raw_distance(requested_distance: float,
                         hits: Sequence[CollisionHit],
                         target_inside: bool,
                         min_distance: float,
                         skin: float) -> Tuple[float, Optional[CollisionHit],
                                               Optional[CollisionHit],
                                               Optional[str], bool]:
    """ Shrink the requested camera distance using one frame of probe data.

    Returns ``(allowed_distance, ray_hit, sphere_hit, active_body,
    penetrated)``.  The distance is always clamped to
    ``[min_distance, requested_distance]`` and shrunk by ``skin`` so the
    camera keeps a small gap from the surface instead of resting exactly on
    it (the "camera pressed against the surface" boundary case).
    """
    # Single pass over the probe results: track the nearest hit of each
    # probe kind and the overall most restrictive hit together, so scenes
    # with many overlapping bodies pay one iteration instead of three.
    ray_hit: Optional[CollisionHit] = None
    sphere_hit: Optional[CollisionHit] = None
    allowed = requested_distance
    active_hit: Optional[CollisionHit] = None

    for hit in hits:
        if hit.probe == PROBE_RAY:
            if ray_hit is None or hit.distance < ray_hit.distance:
                ray_hit = hit
        else:
            if sphere_hit is None or hit.distance < sphere_hit.distance:
                sphere_hit = hit
        candidate = hit.distance - skin
        if candidate < allowed:
            allowed = candidate
            active_hit = hit

    if allowed < min_distance:
        allowed = min_distance
    if active_hit is None:
        active_hit = ray_hit

    if target_inside:
        # The target is embedded in a body: collapse onto the target instead
        # of placing the camera on the far side of the wall.
        allowed = min_distance
        active_body = (active_hit.body if active_hit is not None
                       else "target-inside")
        return allowed, ray_hit, sphere_hit, active_body, True

    penetrated = active_hit is not None and allowed < requested_distance
    active_body = active_hit.body if active_hit is not None else None
    return allowed, ray_hit, sphere_hit, active_body, penetrated


def smooth_distance(current: float, target: float, dt: float,
                    pull_in_time: float = DEFAULT_PULL_IN_TIME,
                    pull_out_time: float = DEFAULT_PULL_OUT_TIME) -> float:
    """ Ease ``current`` toward ``target`` with asymmetric time constants.

    Pull-in (geometry appeared or got closer) is hard-clamped to the target so
    the camera can never be smoothed into a wall, regardless of frame rate.
    Pull-out (geometry receded) follows an exponential approach whose speed is
    governed by ``pull_out_time`` seconds; zero means instant.
    """
    if target <= current:
        # Never stay farther out than the geometry allows.
        return target
    if pull_out_time <= 0.0 or dt <= 0.0:
        return target
    alpha = 1.0 - math.exp(-dt / pull_out_time)
    return current + (target - current) * alpha


def camera_position_for_distance(target_pos: Vec3, view_dir: Vec3,
                                 distance: float) -> Vec3:
    """ Place the camera on the target->camera axis at ``distance``."""
    return (target_pos[0] + view_dir[0] * distance,
            target_pos[1] + view_dir[1] * distance,
            target_pos[2] + view_dir[2] * distance)


def evaluate_bodies(target: Vec3, view: Vec3, requested: float,
                    camera_radius: float,
                    bodies: Sequence[Tuple[Vec3, float, str]],
                    pool: list) -> list:
    """ Fused ray + sphere probe against analytic sphere bodies.

    ``bodies`` is a sequence of ``(center, radius, name)`` tuples.  Hit
    records are reused from ``pool`` (grown on demand) so a steady-state
    frame performs zero allocations; the returned list is the pool prefix
    valid for this frame.  This is the reference hot path mirrored by the
    Panda3D traverser integration, and what the performance gate measures.
    """
    tx, ty, tz = target
    vx, vy, vz = view
    touch = camera_radius
    count = 0

    for center, radius, name in bodies:
        dx = center[0] - tx
        dy = center[1] - ty
        dz = center[2] - tz
        length_sq = dx * dx + dy * dy + dz * dz

        # --- ray / sphere intersection (origin at the target) ---
        # offset = target - center, so its components are -d{xyz}.
        b_coeff = -(dx * vx + dy * vy + dz * vz)
        c_coeff = length_sq - radius * radius
        if c_coeff <= 0.0:
            ray_t = 0.0
        else:
            disc = b_coeff * b_coeff - c_coeff
            if disc >= 0.0:
                # Cheap reject before the sqrt: the nearer root is beyond
                # the requested camera distance and therefore irrelevant.
                neg_b = -b_coeff
                if neg_b * neg_b > (requested + b_coeff) * \
                        (requested + b_coeff) + c_coeff:
                    ray_t = -1.0
                else:
                    sqrt_disc = math.sqrt(disc)
                    root = neg_b - sqrt_disc
                    if root < 0.0:
                        root = neg_b + sqrt_disc
                    ray_t = root if root <= requested else -1.0
            else:
                ray_t = -1.0
        if ray_t >= 0.0:
            if count >= len(pool):
                pool.append(CollisionHit(PROBE_RAY, name, ray_t))
            else:
                record = pool[count]
                record.probe = PROBE_RAY
                record.body = name
                record.distance = ray_t
                record.point = None
            count += 1

        # --- sphere / sphere axis constraint ---
        parallel = -b_coeff
        perp_sq = length_sq - parallel * parallel
        if perp_sq < 0.0:
            perp_sq = 0.0
        limit = touch + radius
        inside_sq = limit * limit - perp_sq
        if inside_sq >= 0.0:
            # Axis-aligned reject without the sqrt: even the most generous
            # touch point (zero perpendicular offset) stays out of reach.
            if parallel - limit < requested:
                sqrt_inside = math.sqrt(inside_sq)
                constrained = parallel - sqrt_inside
                # Bodies whose nearest point on the axis starts beyond the
                # requested camera distance cannot constrain it; reject
                # before touching the hit pool.
                if constrained < requested:
                    if count >= len(pool):
                        pool.append(CollisionHit(PROBE_SPHERE, name,
                                                 constrained))
                    else:
                        record = pool[count]
                        record.probe = PROBE_SPHERE
                        record.body = name
                        record.distance = constrained
                        record.point = None
                    count += 1

    return pool[:count]
