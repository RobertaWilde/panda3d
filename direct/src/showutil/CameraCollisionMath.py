"""Engine-free camera collision, zoom and view-transition math.

The camera controller has one job: produce a camera pose that is safe even
when collision, zooming and fast orbiting happen on the same frame.  This
module contains the complete hot path without importing Panda3D, so it can
be unit-tested, benchmarked and fuzzed in a plain Python process.

Per frame the :class:`CameraRigCore`:

1. sanitizes all external input (dt, angles, zoom, collision bodies),
2. advances the view transition with a shortest-angle, eased interpolation,
3. applies zoom damping (zoom-in may be immediate, zoom-out is gradual),
4. probes the target-to-camera axis with a ray and a camera-sized sphere,
5. hard-clamps the collision distance before smoothing it,
6. records one bounded table row and updates the penetration state machine.

Pull-in is never smoothed: if geometry appears in front of the camera, the
distance shrinks on that same frame.  Only pull-out is eased, so an
obstruction disappearing cannot cause an instant zoom-out.  This asymmetry
is the safety invariant that prevents wall clipping.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

EPSILON = 1e-9
DEFAULT_DT = 1.0 / 60.0
MAX_DT = 0.1

DEFAULT_CAMERA_RADIUS = 0.35
DEFAULT_MIN_DISTANCE = 0.5
DEFAULT_MAX_DISTANCE = 100.0
DEFAULT_SKIN = 0.05
DEFAULT_PULL_IN_TIME = 0.0
DEFAULT_PULL_OUT_TIME = 0.18
DEFAULT_ZOOM_OUT_TIME = 0.12
DEFAULT_VIEW_SWITCH_TIME = 0.22
DEFAULT_MAX_FRAME_BUDGET_MS = 1.0

DEFAULT_LOG_CAPACITY = 256
DEFAULT_TABLE_CAPACITY = 120

MAX_ANGLE_DELTA = 3600.0
DEADBAND = 1e-6

PROBE_RAY = "ray"
PROBE_SPHERE = "sphere"


def _finite(value: float, fallback: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return value if math.isfinite(value) else fallback


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _valid_vec3(value) -> bool:
    if value is None:
        return False
    try:
        if len(value) != 3:
            return False
        return all(math.isfinite(float(component)) for component in value)
    except (TypeError, ValueError, OverflowError):
        return False


def safe_vec3(value, fallback: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    """Return ``value`` as finite tuple, or ``fallback`` when malformed."""
    if not _valid_vec3(value):
        return fallback
    return (float(value[0]), float(value[1]), float(value[2]))


def normalize(value: Vec3,
              fallback: Vec3 = (0.0, 1.0, 0.0)) -> Vec3:
    """Normalize a vector and fall back to a stable axis when degenerate."""
    value = safe_vec3(value, (0.0, 0.0, 0.0))
    length_sq = (value[0] * value[0]
                 + value[1] * value[1]
                 + value[2] * value[2])
    if length_sq <= EPSILON * EPSILON:
        return fallback
    inv_length = 1.0 / math.sqrt(length_sq)
    return (value[0] * inv_length,
            value[1] * inv_length,
            value[2] * inv_length)


def sanitize_dt(dt: float, fallback: float = DEFAULT_DT) -> Tuple[float, bool]:
    """Return a safe frame delta and whether the original value was bad."""
    try:
        dt = float(dt)
    except (TypeError, ValueError, OverflowError):
        return fallback, True
    if not math.isfinite(dt) or dt < 0.0:
        return fallback, True
    if dt == 0.0:
        return 0.0, False
    if dt > MAX_DT:
        return MAX_DT, True
    return dt, False


def sanitize_distance(value: float, fallback: float,
                      minimum: float, maximum: float) -> Tuple[float, bool]:
    """Clamp a distance to a finite supported range."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return _clamp(fallback, minimum, maximum), True
    if not math.isfinite(value):
        return _clamp(fallback, minimum, maximum), True
    clamped = _clamp(value, minimum, maximum)
    return clamped, clamped != value


def sanitize_angle(value: float, fallback: float = 0.0) -> Tuple[float, bool]:
    """Clamp one input angle delta and reject non-finite values."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback, True
    if not math.isfinite(value):
        return fallback, True
    if value < -MAX_ANGLE_DELTA:
        return -MAX_ANGLE_DELTA, True
    if value > MAX_ANGLE_DELTA:
        return MAX_ANGLE_DELTA, True
    return value, False


def wrap_angle(degrees: float) -> float:
    """Wrap an angle to ``[-180, 180)`` without accumulating large values."""
    degrees = _finite(degrees)
    return (degrees + 180.0) % 360.0 - 180.0


def shortest_angle_delta(source: float, target: float) -> float:
    """Return the signed shortest rotation from ``source`` to ``target``."""
    return wrap_angle(_finite(target) - _finite(source))


def smooth_angle(current: float, target: float, dt: float,
                 time_constant: float) -> float:
    """Exponentially ease an angle using the shortest path."""
    current = wrap_angle(current)
    delta = shortest_angle_delta(current, target)
    if abs(delta) <= DEADBAND:
        return wrap_angle(target)
    dt, invalid_dt = sanitize_dt(dt, fallback=0.0)
    if invalid_dt or dt <= 0.0:
        return current
    try:
        time_constant = float(time_constant)
    except (TypeError, ValueError, OverflowError):
        return current
    if not math.isfinite(time_constant) or time_constant <= 0.0:
        return wrap_angle(target)
    alpha = 1.0 - math.exp(-dt / time_constant)
    return wrap_angle(current + delta * _clamp(alpha, 0.0, 1.0))


def orbit_direction(yaw: float, pitch: float) -> Vec3:
    """Unit vector from the orbit target toward the camera.

    ``yaw`` rotates around +Z and ``pitch`` is elevation above the XY plane.
    A zero yaw/pitch therefore places the camera at +Y, looking back at the
    target along -Y.
    """
    yaw = math.radians(_finite(yaw))
    pitch = math.radians(_clamp(_finite(pitch), -89.0, 89.0))
    cos_pitch = math.cos(pitch)
    return (math.sin(yaw) * cos_pitch,
            math.cos(yaw) * cos_pitch,
            math.sin(pitch))


@dataclass(slots=True)
class CollisionHit:
    """One ray or sphere probe result along the target-camera axis."""

    probe: str
    body: str
    distance: float
    point: Optional[Vec3] = None


@dataclass(slots=True)
class DistanceTableRow:
    """One row of the required per-frame camera distance table."""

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
    zoom_distance: Optional[float] = None
    view_yaw: Optional[float] = None
    view_pitch: Optional[float] = None
    degraded: bool = False


@dataclass(slots=True)
class PenetrationEvent:
    """A contiguous interval in which collision constrained the camera."""

    start_frame: int
    start_time: float
    end_frame: Optional[int] = None
    end_time: Optional[float] = None
    body: str = ""
    requested_distance: float = 0.0
    min_allowed_distance: float = float("inf")
    frames: int = 0


@dataclass(slots=True)
class CameraUpdateResult:
    """Result of one :meth:`CameraRigCore.update` call."""

    frame: int
    time: float
    yaw: float
    pitch: float
    direction: Vec3
    target_pos: Vec3
    camera_pos: Vec3
    requested_distance: float
    zoom_distance: float
    raw_allowed_distance: float
    actual_distance: float
    ray_hit_body: Optional[str]
    sphere_hit_body: Optional[str]
    hit_body: Optional[str]
    penetrated: bool
    target_inside: bool
    transitioning: bool
    degraded: bool


class CameraDistanceTable:
    """Bounded ring buffer of per-frame camera distance rows."""

    def __init__(self, capacity: int = DEFAULT_TABLE_CAPACITY):
        capacity = int(_clamp(_finite(capacity, DEFAULT_TABLE_CAPACITY),
                              1, 1_000_000))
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
        header = ("frame  requested   zoom    raw    actual  "
                  "ray-hit        sphere-hit     active-hit")
        lines = [header]
        for row in list(self._rows)[-max(1, int(max_rows)):]:
            zoom = row.zoom_distance
            zoom_text = "-" if zoom is None else f"{zoom:.3f}"
            lines.append(
                f"{row.frame:5d}  {row.requested_distance:9.3f}  "
                f"{zoom_text:>6}  {row.raw_allowed_distance:5.3f}  "
                f"{row.actual_distance:6.3f}  "
                f"{str(row.ray_hit_body):<13}  "
                f"{str(row.sphere_hit_body):<13}  "
                f"{str(row.hit_body):<13}")
        return "\n".join(lines)


class PenetrationLog:
    """Bounded penetration-episode recorder."""

    def __init__(self, capacity: int = DEFAULT_LOG_CAPACITY, callback=None):
        capacity = int(_clamp(_finite(capacity, DEFAULT_LOG_CAPACITY),
                              1, 1_000_000))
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
        if hit_body is not None:
            if self._active is None:
                self._active = PenetrationEvent(
                    start_frame=frame,
                    start_time=_finite(time),
                    body=hit_body,
                    requested_distance=_finite(requested_distance),
                    min_allowed_distance=_finite(allowed_distance),
                    frames=1)
            else:
                event = self._active
                event.frames += 1
                event.min_allowed_distance = min(
                    event.min_allowed_distance, _finite(allowed_distance))
                if hit_body:
                    event.body = hit_body
        elif self._active is not None:
            self._finish(frame, time)

    def _finish(self, frame: int, time: float) -> None:
        event = self._active
        if event is None:
            return
        event.end_frame = frame
        event.end_time = _finite(time)
        self._events.append(event)
        self._active = None
        if self._callback is not None:
            self._callback(event)

    def flush(self, frame: int, time: float) -> None:
        if self._active is not None:
            self._finish(frame, time)

    def clear(self) -> None:
        self._events.clear()
        self._active = None


def ray_sphere_hit(origin: Vec3, direction: Vec3,
                   center: Vec3, radius: float) -> Optional[float]:
    """Return the first positive ray/sphere intersection distance."""
    origin = safe_vec3(origin)
    center = safe_vec3(center)
    radius = _finite(radius, -1.0)
    if radius < 0.0:
        return None
    direction = normalize(direction)

    ox = origin[0] - center[0]
    oy = origin[1] - center[1]
    oz = origin[2] - center[2]
    c_coeff = ox * ox + oy * oy + oz * oz - radius * radius
    if c_coeff <= 0.0:
        return 0.0

    b_coeff = ox * direction[0] + oy * direction[1] + oz * direction[2]
    disc = b_coeff * b_coeff - c_coeff
    if disc < 0.0:
        return None
    sqrt_disc = math.sqrt(disc)
    root = -b_coeff - sqrt_disc
    if root < 0.0:
        root = -b_coeff + sqrt_disc
    if root < 0.0 or not math.isfinite(root):
        return None
    return root


def sphere_sphere_clearance(center_a: Vec3, radius_a: float,
                            center_b: Vec3, radius_b: float) -> float:
    """Return center distance minus both radii; negative means overlap."""
    center_a = safe_vec3(center_a)
    center_b = safe_vec3(center_b)
    radius_a = max(0.0, _finite(radius_a))
    radius_b = max(0.0, _finite(radius_b))
    dx = center_a[0] - center_b[0]
    dy = center_a[1] - center_b[1]
    dz = center_a[2] - center_b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz) - radius_a - radius_b


def sphere_axis_constraint(target: Vec3, view: Vec3, requested: float,
                           camera_radius: float,
                           center: Vec3, radius: float) -> Optional[float]:
    """Largest axis distance at which two spheres stop overlapping.

    ``view`` is the normalized direction from ``target`` toward the camera.
    The result is measured along that axis and is ``None`` when the body
    cannot constrain the requested camera position.
    """
    target = safe_vec3(target)
    center = safe_vec3(center)
    view = normalize(view)
    requested = max(0.0, _finite(requested))
    camera_radius = max(0.0, _finite(camera_radius))
    radius = max(0.0, _finite(radius))

    dx = center[0] - target[0]
    dy = center[1] - target[1]
    dz = center[2] - target[2]
    parallel = dx * view[0] + dy * view[1] + dz * view[2]
    length_sq = dx * dx + dy * dy + dz * dz
    perp_sq = max(length_sq - parallel * parallel, 0.0)
    touch = camera_radius + radius
    inside_sq = touch * touch - perp_sq
    if inside_sq < 0.0:
        return None
    constrained = parallel - math.sqrt(inside_sq)
    if not math.isfinite(constrained) or constrained >= requested:
        return None
    return constrained


def evaluate_bodies(target: Vec3, view: Vec3, requested: float,
                    camera_radius: float,
                    bodies: Sequence[Tuple[Vec3, float, str]],
                    pool: list) -> list:
    """Fused ray and sphere probes with a reusable hit pool.

    ``bodies`` contains ``(center, radius, name)`` tuples in the same space
    as ``target`` and ``view``.  Malformed bodies are skipped rather than
    raising, which is the degraded mode used for untrusted scene data.
    """
    target = safe_vec3(target)
    view = normalize(view)
    requested = max(0.0, _finite(requested))
    camera_radius = max(0.0, _finite(camera_radius))
    tx, ty, tz = target
    vx, vy, vz = view
    count = 0

    if bodies is None:
        return pool[:0]

    for body in bodies:
        try:
            center, radius, name = body
            radius = float(radius)
        except (TypeError, ValueError, OverflowError):
            continue
        if not _valid_vec3(center):
            continue
        center = safe_vec3(center)
        if not math.isfinite(radius) or radius < 0.0:
            continue

        dx = center[0] - tx
        dy = center[1] - ty
        dz = center[2] - tz
        length_sq = dx * dx + dy * dy + dz * dz
        radius_sq = radius * radius

        b_coeff = -(dx * vx + dy * vy + dz * vz)
        c_coeff = length_sq - radius_sq
        if c_coeff <= 0.0:
            ray_t = 0.0
        else:
            disc = b_coeff * b_coeff - c_coeff
            if disc >= 0.0:
                sqrt_disc = math.sqrt(disc)
                root = -b_coeff - sqrt_disc
                if root < 0.0:
                    root = -b_coeff + sqrt_disc
                ray_t = root if 0.0 <= root <= requested else -1.0
            else:
                ray_t = -1.0

        if ray_t >= 0.0:
            name = str(name)
            if count >= len(pool):
                pool.append(CollisionHit(PROBE_RAY, name, ray_t))
            else:
                hit = pool[count]
                hit.probe = PROBE_RAY
                hit.body = name
                hit.distance = ray_t
                hit.point = None
            count += 1

        parallel = -b_coeff
        perp_sq = max(length_sq - parallel * parallel, 0.0)
        touch = camera_radius + radius
        inside_sq = touch * touch - perp_sq
        if inside_sq >= 0.0:
            constrained = parallel - math.sqrt(inside_sq)
            if 0.0 <= constrained < requested:
                name = str(name)
                if count >= len(pool):
                    pool.append(CollisionHit(
                        PROBE_SPHERE, name, constrained))
                else:
                    hit = pool[count]
                    hit.probe = PROBE_SPHERE
                    hit.body = name
                    hit.distance = constrained
                    hit.point = None
                count += 1

    return pool[:count]


def resolve_raw_distance(
        requested_distance: float,
        hits: Sequence[CollisionHit],
        target_inside: bool,
        min_distance: float,
        skin: float) -> Tuple[float, Optional[CollisionHit],
                              Optional[CollisionHit],
                              Optional[str], bool]:
    """Resolve one frame of probe data into a hard, safe distance."""
    min_distance = max(0.0, _finite(min_distance, DEFAULT_MIN_DISTANCE))
    requested_distance = max(
        min_distance, _finite(requested_distance, min_distance))
    skin = max(0.0, _finite(skin, DEFAULT_SKIN))

    ray_hit: Optional[CollisionHit] = None
    sphere_hit: Optional[CollisionHit] = None
    active_hit: Optional[CollisionHit] = None
    allowed = requested_distance

    for hit in hits or ():
        distance = _finite(getattr(hit, "distance", float("inf")),
                           float("inf"))
        if distance == float("inf"):
            continue
        if getattr(hit, "probe", None) == PROBE_RAY:
            if ray_hit is None or distance < ray_hit.distance:
                ray_hit = hit
        else:
            if sphere_hit is None or distance < sphere_hit.distance:
                sphere_hit = hit
        candidate = distance - skin
        if candidate < allowed:
            allowed = candidate
            active_hit = hit

    allowed = _clamp(allowed, min_distance, requested_distance)
    if active_hit is None:
        active_hit = ray_hit

    if target_inside:
        active_body = (active_hit.body if active_hit is not None
                       else "target-inside")
        return min_distance, ray_hit, sphere_hit, active_body, True

    penetrated = active_hit is not None and allowed < requested_distance
    active_body = active_hit.body if active_hit is not None else None
    return allowed, ray_hit, sphere_hit, active_body, penetrated


def smooth_distance(current: float, target: float, dt: float,
                    pull_in_time: float = DEFAULT_PULL_IN_TIME,
                    pull_out_time: float = DEFAULT_PULL_OUT_TIME) -> float:
    """Ease a distance asymmetrically without ever crossing the hard limit."""
    target = _finite(target, 0.0)
    current = _finite(current, target)

    if target <= current:
        return target
    if abs(target - current) <= DEADBAND:
        return target

    dt, invalid_dt = sanitize_dt(dt, fallback=0.0)
    if invalid_dt or dt <= 0.0:
        return current

    try:
        pull_out_time = float(pull_out_time)
    except (TypeError, ValueError, OverflowError):
        pull_out_time = DEFAULT_PULL_OUT_TIME
    if not math.isfinite(pull_out_time) or pull_out_time <= 0.0:
        return target

    alpha = 1.0 - math.exp(-dt / pull_out_time)
    result = current + (target - current) * _clamp(alpha, 0.0, 1.0)
    if abs(target - result) <= DEADBAND:
        return target
    return _clamp(result, current, target)


def camera_position_for_distance(target_pos: Vec3, view_dir: Vec3,
                                 distance: float) -> Vec3:
    """Place the camera on ``target + normalize(view) * distance``."""
    target_pos = safe_vec3(target_pos)
    view_dir = normalize(view_dir)
    distance = max(0.0, _finite(distance))
    return (target_pos[0] + view_dir[0] * distance,
            target_pos[1] + view_dir[1] * distance,
            target_pos[2] + view_dir[2] * distance)


def select_ray_hit(hits: Sequence[CollisionHit]) -> Optional[CollisionHit]:
    """Return the nearest ray-probe hit, if any."""
    best: Optional[CollisionHit] = None
    for hit in hits or ():
        if hit.probe != PROBE_RAY:
            continue
        if best is None or hit.distance < best.distance:
            best = hit
    return best


def select_sphere_hit(hits: Sequence[CollisionHit]) -> Optional[CollisionHit]:
    """Return the most restrictive sphere-probe hit, if any."""
    best: Optional[CollisionHit] = None
    for hit in hits or ():
        if hit.probe != PROBE_SPHERE:
            continue
        if best is None or hit.distance < best.distance:
            best = hit
    return best


class CameraRigCore:
    """Stateful, engine-free camera rig used by the Panda3D adapter.

    The core keeps the externally requested zoom separate from the
    collision-resolved distance.  This is important: collision pull-in must
    be immediate, while zoom-out and collision pull-out are damped.
    """

    def __init__(self,
                 yaw: float = 0.0,
                 pitch: float = 15.0,
                 distance: float = 6.0,
                 camera_radius: float = DEFAULT_CAMERA_RADIUS,
                 min_distance: float = DEFAULT_MIN_DISTANCE,
                 max_distance: float = DEFAULT_MAX_DISTANCE,
                 skin: float = DEFAULT_SKIN,
                 pull_out_time: float = DEFAULT_PULL_OUT_TIME,
                 zoom_out_time: float = DEFAULT_ZOOM_OUT_TIME,
                 view_switch_time: float = DEFAULT_VIEW_SWITCH_TIME,
                 target: Vec3 = (0.0, 0.0, 0.0),
                 table_capacity: int = DEFAULT_TABLE_CAPACITY,
                 log_capacity: int = DEFAULT_LOG_CAPACITY,
                 on_penetration_closed=None):
        self.min_distance = max(0.0, _finite(
            min_distance, DEFAULT_MIN_DISTANCE))
        self.max_distance = max(self.min_distance, _finite(
            max_distance, DEFAULT_MAX_DISTANCE))
        self.camera_radius = max(0.0, _finite(
            camera_radius, DEFAULT_CAMERA_RADIUS))
        self.skin = max(0.0, _finite(skin, DEFAULT_SKIN))
        self.pull_out_time = max(0.0, _finite(
            pull_out_time, DEFAULT_PULL_OUT_TIME))
        self.zoom_out_time = max(0.0, _finite(
            zoom_out_time, DEFAULT_ZOOM_OUT_TIME))
        self.view_switch_time = max(0.0, _finite(
            view_switch_time, DEFAULT_VIEW_SWITCH_TIME))

        self.yaw = wrap_angle(_finite(yaw))
        self.pitch = _clamp(_finite(pitch), -89.0, 89.0)
        self.target_pos = safe_vec3(target)

        distance, _ = sanitize_distance(
            distance, self.min_distance, self.min_distance, self.max_distance)
        self.requested_distance = distance
        self.actual_distance = distance
        self.zoom_distance = distance

        self.frame = 0
        self.time = 0.0
        self.enabled = True
        self.target_inside = False
        self.last_result: Optional[CameraUpdateResult] = None
        self.degraded = False
        self.over_budget_count = 0

        self.table = CameraDistanceTable(table_capacity)
        self.log = PenetrationLog(log_capacity,
                                  callback=on_penetration_closed)
        self._hit_pool: list[CollisionHit] = []

        self._transition_start_yaw = self.yaw
        self._transition_start_pitch = self.pitch
        self._transition_target_yaw = self.yaw
        self._transition_target_pitch = self.pitch
        self._transition_duration = 0.0
        self._transition_elapsed = 0.0
        self._transitioning = False

    def set_target(self, target: Vec3) -> bool:
        """Update the orbit target; malformed positions are ignored."""
        if not _valid_vec3(target):
            self.degraded = True
            return False
        self.target_pos = safe_vec3(target)
        return True

    def set_requested_distance(self, distance: float) -> bool:
        """Set the user's zoom target, clamping invalid values safely."""
        value, invalid = sanitize_distance(
            distance, self.requested_distance,
            self.min_distance, self.max_distance)
        self.requested_distance = value
        if invalid:
            self.degraded = True
        return not invalid

    def zoom(self, amount: float,
             step_scale: float = 0.12) -> bool:
        """Apply a wheel-like zoom delta.

        Positive ``amount`` means zoom in.  The multiplier is exponential so
        repeated input over a long session stays symmetric and monotonic.
        """
        try:
            amount = float(amount)
        except (TypeError, ValueError, OverflowError):
            self.degraded = True
            return False
        if not math.isfinite(amount):
            self.degraded = True
            return False
        amount = _clamp(amount, -20.0, 20.0)
        step_scale = max(0.0, _finite(step_scale, 0.12))
        factor = math.exp(-amount * step_scale)
        return self.set_requested_distance(
            self.requested_distance * factor)

    def rotate(self, yaw_delta: float, pitch_delta: float = 0.0) -> bool:
        """Orbit the camera by angle deltas without introducing a jump."""
        # Materialize the current interpolation sample first.  Otherwise a
        # drag during a view switch would restart from a stale angle and the
        # camera would visibly jump.
        if self._transitioning:
            self._sample_transition()

        yaw_delta, bad_yaw = sanitize_angle(yaw_delta)
        pitch_delta, bad_pitch = sanitize_angle(pitch_delta)
        if bad_yaw or bad_pitch:
            self.degraded = True

        self.yaw = wrap_angle(self.yaw + yaw_delta)
        self.pitch = _clamp(self.pitch + pitch_delta, -89.0, 89.0)
        self._transitioning = False
        return not (bad_yaw or bad_pitch)

    def switch_view(self, yaw: float, pitch: float,
                    duration: Optional[float] = None,
                    distance: Optional[float] = None) -> bool:
        """Ease to a new view using the shortest angular path."""
        if self._transitioning:
            self._sample_transition()

        yaw, bad_yaw = sanitize_angle(yaw)
        pitch, bad_pitch = sanitize_angle(pitch)
        if bad_yaw or bad_pitch:
            # A malformed preset must not move the camera at all.
            self.degraded = True
            return False

        if duration is None:
            duration = self.view_switch_time
        duration = _clamp(_finite(duration, self.view_switch_time),
                          0.0, 2.0)

        self._transition_start_yaw = self.yaw
        self._transition_start_pitch = self.pitch
        self._transition_target_yaw = (
            self.yaw + shortest_angle_delta(self.yaw, yaw))
        self._transition_target_pitch = _clamp(pitch, -89.0, 89.0)
        self._transition_duration = duration
        self._transition_elapsed = 0.0

        if duration <= EPSILON:
            self.yaw = wrap_angle(self._transition_target_yaw)
            self.pitch = self._transition_target_pitch
            self._transitioning = False
        else:
            self._transitioning = True

        if distance is not None:
            self.set_requested_distance(distance)
        return True

    def _sample_transition(self) -> None:
        if not self._transitioning:
            return
        duration = self._transition_duration
        if duration <= EPSILON:
            t = 1.0
        else:
            t = _clamp(self._transition_elapsed / duration, 0.0, 1.0)
        # Smoothstep has zero slope at both ends, so the switch neither pops
        # at the start nor snaps when it reaches the destination.
        eased = t * t * (3.0 - 2.0 * t)
        self.yaw = wrap_angle(
            self._transition_start_yaw
            + (self._transition_target_yaw
               - self._transition_start_yaw) * eased)
        self.pitch = (
            self._transition_start_pitch
            + (self._transition_target_pitch
               - self._transition_start_pitch) * eased)

    def _advance_view(self, dt: float) -> None:
        if not self._transitioning:
            return
        self._transition_elapsed += dt
        if self._transition_elapsed >= self._transition_duration - EPSILON:
            self.yaw = wrap_angle(self._transition_target_yaw)
            self.pitch = self._transition_target_pitch
            self._transitioning = False
            self._transition_elapsed = self._transition_duration
        else:
            self._sample_transition()

    @property
    def transitioning(self) -> bool:
        return self._transitioning

    def sync_pose(self, yaw: float, pitch: float,
                  distance: float) -> None:
        """Adopt an externally observed pose without creating a transition."""
        self.yaw = wrap_angle(_finite(yaw, self.yaw))
        self.pitch = _clamp(_finite(pitch, self.pitch), -89.0, 89.0)
        distance, _ = sanitize_distance(
            distance, self.actual_distance,
            self.min_distance, self.max_distance)
        self.requested_distance = distance
        self.actual_distance = distance
        self.zoom_distance = distance
        self._transitioning = False

    def update(self, dt: float,
               bodies: Optional[Sequence[Tuple[Vec3, float, str]]] = None,
               frame_budget_ms: float = DEFAULT_MAX_FRAME_BUDGET_MS,
               hits: Optional[Sequence[CollisionHit]] = None
               ) -> CameraUpdateResult:
        """Advance one frame and return the resolved camera pose."""
        dt, bad_dt = sanitize_dt(dt, fallback=0.0)
        frame_degraded = bad_dt
        self.degraded = False
        self.frame += 1
        self.time += dt

        if not self.enabled:
            direction = orbit_direction(self.yaw, self.pitch)
            camera_pos = camera_position_for_distance(
                self.target_pos, direction, self.actual_distance)
            result = CameraUpdateResult(
                frame=self.frame, time=self.time, yaw=self.yaw,
                pitch=self.pitch, direction=direction,
                target_pos=self.target_pos, camera_pos=camera_pos,
                requested_distance=self.requested_distance,
                zoom_distance=self.zoom_distance,
                raw_allowed_distance=self.actual_distance,
                actual_distance=self.actual_distance,
                ray_hit_body=None, sphere_hit_body=None, hit_body=None,
                penetrated=False, target_inside=self.target_inside,
                transitioning=self._transitioning, degraded=frame_degraded)
            self.last_result = result
            return result

        self._advance_view(dt)

        zoom_distance = smooth_distance(
            self.zoom_distance, self.requested_distance, dt,
            pull_in_time=DEFAULT_PULL_IN_TIME,
            pull_out_time=self.zoom_out_time)
        if not math.isfinite(zoom_distance):
            zoom_distance = self.actual_distance
            frame_degraded = True

        direction = orbit_direction(self.yaw, self.pitch)
        if hits is None:
            hits = evaluate_bodies(
                self.target_pos, direction, zoom_distance,
                self.camera_radius, bodies or (), self._hit_pool)

        target_inside = False
        for hit in hits:
            if hit.distance <= self.skin:
                target_inside = True
                break
        self.target_inside = target_inside

        allowed, ray_hit, sphere_hit, active_body, penetrated = (
            resolve_raw_distance(
                zoom_distance, hits, target_inside,
                self.min_distance, self.skin))

        smoothed = smooth_distance(
            self.actual_distance, allowed, dt,
            pull_in_time=DEFAULT_PULL_IN_TIME,
            pull_out_time=self.pull_out_time)
        # Defence in depth: even a future smoothing change cannot cross the
        # hard collision limit on a frame.
        smoothed = _clamp(smoothed, self.min_distance, allowed)
        if abs(smoothed - allowed) <= DEADBAND:
            smoothed = allowed

        self.zoom_distance = zoom_distance
        self.actual_distance = smoothed
        camera_pos = camera_position_for_distance(
            self.target_pos, direction, smoothed)

        ray_body = ray_hit.body if ray_hit is not None else None
        sphere_body = sphere_hit.body if sphere_hit is not None else None
        row = DistanceTableRow(
            frame=self.frame,
            time=self.time,
            camera_pos=camera_pos,
            target_pos=self.target_pos,
            requested_distance=self.requested_distance,
            ray_hit_body=ray_body,
            sphere_hit_body=sphere_body,
            hit_body=active_body,
            raw_allowed_distance=allowed,
            actual_distance=smoothed,
            penetrated=penetrated,
            zoom_distance=zoom_distance,
            view_yaw=self.yaw,
            view_pitch=self.pitch,
            degraded=frame_degraded)
        self.table.add_row(row)
        self.log.update(self.frame, self.time, active_body,
                        self.requested_distance, allowed)

        self.degraded = frame_degraded
        result = CameraUpdateResult(
            frame=self.frame,
            time=self.time,
            yaw=self.yaw,
            pitch=self.pitch,
            direction=direction,
            target_pos=self.target_pos,
            camera_pos=camera_pos,
            requested_distance=self.requested_distance,
            zoom_distance=zoom_distance,
            raw_allowed_distance=allowed,
            actual_distance=smoothed,
            ray_hit_body=ray_body,
            sphere_hit_body=sphere_body,
            hit_body=active_body,
            penetrated=penetrated,
            target_inside=target_inside,
            transitioning=self._transitioning,
            degraded=frame_degraded)
        self.last_result = result
        return result


# Backwards-compatible name used by earlier camera-collision integrations.
CameraCollisionMath = CameraRigCore


__all__ = [
    "CameraCollisionMath",
    "CameraDistanceTable",
    "CameraRigCore",
    "CameraUpdateResult",
    "CollisionHit",
    "DEADBAND",
    "DEFAULT_CAMERA_RADIUS",
    "DEFAULT_DT",
    "DEFAULT_LOG_CAPACITY",
    "DEFAULT_MAX_DISTANCE",
    "DEFAULT_MAX_FRAME_BUDGET_MS",
    "DEFAULT_MIN_DISTANCE",
    "DEFAULT_PULL_IN_TIME",
    "DEFAULT_PULL_OUT_TIME",
    "DEFAULT_SKIN",
    "DEFAULT_TABLE_CAPACITY",
    "DEFAULT_VIEW_SWITCH_TIME",
    "DEFAULT_ZOOM_OUT_TIME",
    "DistanceTableRow",
    "EPSILON",
    "MAX_DT",
    "PROBE_RAY",
    "PROBE_SPHERE",
    "PenetrationEvent",
    "PenetrationLog",
    "camera_position_for_distance",
    "evaluate_bodies",
    "normalize",
    "orbit_direction",
    "ray_sphere_hit",
    "resolve_raw_distance",
    "safe_vec3",
    "sanitize_angle",
    "sanitize_distance",
    "sanitize_dt",
    "select_ray_hit",
    "select_sphere_hit",
    "shortest_angle_delta",
    "smooth_angle",
    "smooth_distance",
    "sphere_axis_constraint",
    "sphere_sphere_clearance",
    "wrap_angle",
]
