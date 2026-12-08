"""Pure-Python interaction-target selection math.

This module deliberately imports nothing from Panda3D.  It implements the
correct rule for "which interactable is the player actually looking at":

* the interaction ray is the exact sight line (camera through the reticle
  or mouse, or a player/camera facing ray);
* every interactable and every line-of-sight blocker is tested against the
  ray and receives a real parametric distance along that ray;
* all ray hits are ordered front-to-back and the nearest surface wins.
  When the nearest surface belongs to an interactable, that interactable is
  the target; when it belongs to a non-interactable occluder, the line of
  sight is blocked and no target is selected;
* hidden / disabled / out-of-range interactables never win.

Because the engine-facing :class:`~showutil.InteractionSelector.InteractionSelector`
feeds real ``CollisionEntry`` hits into :func:`resolve_hits`, the ranking
logic has a single, engine-independent source of truth that is fully unit
testable and benchmarkable without a graphics context or a Panda3D build.

The reported bug -- two overlapping pickups where the interaction key
triggers the farther one -- is reproduced by :func:`select_legacy_target`,
the pre-fix scan that keeps the farthest ray hit.  It is kept as the
``"now"`` performance baseline used by
``tests/showutil/bench_interaction_selection.py`` and as a regression
witness in the test suite.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Iterable, NamedTuple, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]

#: Hit classification: a registered interactable.
KIND_INTERACTABLE = "interactable"
#: Hit classification: non-interactable geometry that blocks sight.
KIND_OCCLUDER = "occluder"

#: Selection outcomes, recorded on every :class:`SelectionResult`.
REASON_SELECTED = "selected"
REASON_NO_CANDIDATE = "no-candidate"
REASON_NO_HIT = "no-hit"
REASON_OUT_OF_RANGE = "out-of-range"
REASON_OCCLUDED = "occluded"

#: Default floating-point tolerance for tangent / co-located hits.
EPSILON = 1e-9

#: Stable ordering offset used for occluder hits in tie-breaking.
OCCLUDER_ORDER_OFFSET = 1_000_000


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


def v_length(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def normalize(v: Vec3) -> Vec3:
    """Return ``v`` normalized; zero vectors are returned unchanged."""
    length_sq = v_dot(v, v)
    if length_sq <= 0.0:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / math.sqrt(length_sq)
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def ray_sphere_entry(origin: Vec3, direction: Vec3,
                     center: Vec3, radius: float) -> Optional[float]:
    """Return the near-entry parametric distance of a ray/sphere hit.

    ``direction`` should be normalized so the returned value is the
    geometric distance from ``origin`` to the first surface contact.
    Returns ``None`` when the ray misses the sphere or the sphere is only
    behind the origin.  A ray starting inside the sphere returns ``0.0``
    (the first contact is the origin itself).
    """
    ox = origin[0] - center[0]
    oy = origin[1] - center[1]
    oz = origin[2] - center[2]
    b_coeff = ox * direction[0] + oy * direction[1] + oz * direction[2]
    c_coeff = ox * ox + oy * oy + oz * oz - radius * radius

    if c_coeff <= 0.0:
        # Origin is inside (or on) the sphere.
        return 0.0

    discriminant = b_coeff * b_coeff - c_coeff
    if discriminant < 0.0:
        if discriminant > -EPSILON:
            discriminant = 0.0
        else:
            return None

    root = math.sqrt(discriminant)
    near_t = -b_coeff - root
    if near_t >= 0.0:
        return near_t

    far_t = -b_coeff + root
    if far_t < 0.0:
        return None
    # The origin is outside but the near root is negative: the ray points
    # away while the far root is positive, which cannot happen for a
    # correct quadratic; guard anyway by reporting the far entry.
    return max(far_t, 0.0)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Ray:
    """A sight ray: origin plus a direction (normalized on construction)."""

    origin: Vec3
    direction: Vec3

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", normalize(self.direction))

    def point_at(self, distance: float) -> Vec3:
        return v_add(self.origin, v_scale(self.direction, distance))


@dataclass(frozen=True)
class RayHit:
    """One ray intersection, in ray-distance order."""

    target_id: str
    distance: float
    point: Vec3
    kind: str = KIND_INTERACTABLE
    #: Registration sequence; breaks exact-distance ties deterministically.
    order: int = 0


@dataclass
class InteractionTarget:
    """An interactable represented by a sphere proxy for the math core."""

    target_id: str
    center: Vec3
    radius: float
    visible: bool = True
    enabled: bool = True
    #: Per-target interaction reach; overrides the frame ``max_distance``.
    max_distance: Optional[float] = None
    #: Explicit tie-break order; ``None`` uses registration enumeration.
    order: Optional[int] = None
    #: Arbitrary game data (callback, item definition, ...).
    data: Any = None


@dataclass(frozen=True)
class Occluder:
    """A non-interactable sphere that can block the sight line."""

    occluder_id: str
    center: Vec3
    radius: float
    order: int = 0


@dataclass
class SelectionResult:
    """The outcome of one per-frame target judgment."""

    selected_id: Optional[str]
    reason: str
    ray: Ray
    #: Every hit, sorted front-to-back (including out-of-range targets).
    hits: Sequence[RayHit] = field(default_factory=tuple)
    #: Interactable hits only, sorted front-to-back.
    target_hits: Sequence[RayHit] = field(default_factory=tuple)
    blocker_id: Optional[str] = None
    blocker_distance: Optional[float] = None
    frame: Optional[int] = None

    @property
    def selected_hit(self) -> Optional[RayHit]:
        if self.selected_id is None:
            return None
        for hit in self.hits:
            if hit.target_id == self.selected_id and hit.kind == KIND_INTERACTABLE:
                return hit
        return None

    @property
    def selected_distance(self) -> Optional[float]:
        hit = self.selected_hit
        return None if hit is None else hit.distance

    def format_text(self) -> str:
        """A single-line HUD summary consistent with the recorded hits."""
        if self.selected_id is not None:
            distance = self.selected_distance
            distance_text = "?" if distance is None else f"{distance:.2f}m"
            return (f"interaction target: {self.selected_id} "
                    f"@ {distance_text} [{self.reason}] "
                    f"({len(self.target_hits)} interactable hit(s))")
        if self.reason == REASON_OCCLUDED:
            return (f"no interaction target: sight blocked by "
                    f"{self.blocker_id} @ {self.blocker_distance:.2f}m")
        return f"no interaction target: {self.reason}"


class SelectionLog:
    """Ring buffer of per-frame :class:`SelectionResult` records.

    This gives the game (and the test/benchmark harness) an auditable
    "sight ray -> ordered hits -> chosen target -> distance" history, the
    same data a HUD or a misselection telemetry export would consume.
    """

    def __init__(self, capacity: int = 120):
        self._records: Deque[SelectionResult] = deque(maxlen=capacity)

    def record(self, result: SelectionResult) -> SelectionResult:
        self._records.append(result)
        return result

    @property
    def records(self) -> Sequence[SelectionResult]:
        return list(self._records)

    @property
    def latest(self) -> Optional[SelectionResult]:
        return self._records[-1] if self._records else None

    def clear(self) -> None:
        self._records.clear()

    def format_table(self, max_rows: int = 10) -> str:
        lines = ["frame | selected | distance | reason | ordered hits"]
        for result in list(self._records)[-max_rows:]:
            frame = "-" if result.frame is None else str(result.frame)
            selected = result.selected_id or "-"
            distance = result.selected_distance
            distance_text = "-" if distance is None else f"{distance:.2f}"
            ordered = ",".join(
                f"{hit.target_id}:{hit.distance:.2f}" for hit in result.hits)
            lines.append(f"{frame} | {selected} | {distance_text} | "
                         f"{result.reason} | {ordered}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Selection rules
# ---------------------------------------------------------------------------

def _within_range(distance: float, max_distance: Optional[float]) -> bool:
    return max_distance is None or distance <= max_distance + EPSILON


def resolve_hits(ray: Ray,
                 hits: Iterable[RayHit],
                 max_distance: Optional[float] = None,
                 frame: Optional[int] = None) -> SelectionResult:
    """Resolve a precomputed set of ray hits into the correct target.

    This is the engine-independent decision seam used by the Panda3D
    integration: the traverser supplies one :class:`RayHit` per collision
    entry (with the real engine distance), and this function applies the
    nearest-visible-surface rule.
    """
    all_hits = tuple(sorted(hits, key=lambda hit: (hit.distance, hit.order)))
    target_hits = tuple(hit for hit in all_hits
                        if hit.kind == KIND_INTERACTABLE)

    # Surfaces allowed to win: in-range interactables plus every occluder.
    surface_hits = [
        hit for hit in all_hits
        if hit.kind != KIND_INTERACTABLE
        or _within_range(hit.distance, max_distance)
    ]

    if not surface_hits:
        return SelectionResult(
            selected_id=None, reason=REASON_NO_HIT, ray=ray,
            hits=all_hits, target_hits=target_hits, frame=frame)

    nearest = surface_hits[0]
    if nearest.kind == KIND_INTERACTABLE:
        return SelectionResult(
            selected_id=nearest.target_id, reason=REASON_SELECTED, ray=ray,
            hits=all_hits, target_hits=target_hits, frame=frame)

    return SelectionResult(
        selected_id=None, reason=REASON_OCCLUDED, ray=ray,
        hits=all_hits, target_hits=target_hits,
        blocker_id=nearest.target_id, blocker_distance=nearest.distance,
        frame=frame)


class Decision(NamedTuple):
    """Compact per-frame decision produced by the lean hot path."""

    selected_id: Optional[str]
    reason: str
    selected_distance: Optional[float]
    blocker_id: Optional[str] = None
    blocker_distance: Optional[float] = None


def decide_hits(hits: Iterable[RayHit],
                max_distance: Optional[float] = None) -> Decision:
    """Nearest-surface decision over precomputed hits in one pass.

    This is the allocation-conscious kernel shared by the Panda3D
    integration: no sorting and no per-hit objects are created beyond the
    ``RayHit`` list the caller already built.  Exact-distance ties go to
    the hit with the smallest ``order`` (registration order), matching
    :func:`resolve_hits`.
    """
    best_target_id: Optional[str] = None
    best_target_distance = float("inf")
    best_target_order = 0
    best_occluder_id: Optional[str] = None
    best_occluder_distance = float("inf")
    best_occluder_order = 0

    for hit in hits:
        if hit.kind == KIND_INTERACTABLE:
            if not _within_range(hit.distance, max_distance):
                continue
            if (best_target_id is None
                    or hit.distance < best_target_distance
                    or (hit.distance == best_target_distance
                        and hit.order < best_target_order)):
                best_target_id = hit.target_id
                best_target_distance = hit.distance
                best_target_order = hit.order
        else:
            if (best_occluder_id is None
                    or hit.distance < best_occluder_distance
                    or (hit.distance == best_occluder_distance
                        and hit.order < best_occluder_order)):
                best_occluder_id = hit.target_id
                best_occluder_distance = hit.distance
                best_occluder_order = hit.order

    if best_target_id is None:
        if best_occluder_id is not None:
            return Decision(None, REASON_OCCLUDED, None,
                            best_occluder_id, best_occluder_distance)
        return Decision(None, REASON_NO_HIT, None)
    if (best_occluder_id is not None
            and best_occluder_distance < best_target_distance):
        return Decision(None, REASON_OCCLUDED, None,
                        best_occluder_id, best_occluder_distance)
    return Decision(best_target_id, REASON_SELECTED, best_target_distance)


def decide(ray: Ray,
           targets: Sequence[InteractionTarget],
           occluders: Sequence[Occluder] = (),
           max_distance: Optional[float] = None) -> Decision:
    """Lean single-pass selection over analytic sphere proxies.

    This is the per-frame judgment kernel whose cost is gated against
    :func:`select_legacy_target` by
    ``tests/showutil/bench_interaction_selection.py`` (budget: at most
    ``1.05x`` of the pre-fix scan).  It performs exactly one ray/sphere
    test per candidate and tracks the nearest target and nearest occluder
    with scalar state; the richer :func:`select_interaction_target` adds
    the ordered hit audit record on top.
    """
    if not isinstance(ray, Ray):
        ray = Ray(ray[0], ray[1])

    best_target_id: Optional[str] = None
    best_target_distance = float("inf")
    candidate_count = 0

    for target in targets:
        if not target.visible or not target.enabled:
            continue
        candidate_count += 1
        distance = ray_sphere_entry(
            ray.origin, ray.direction, target.center, target.radius)
        if distance is None:
            continue
        limit = target.max_distance
        if limit is None:
            limit = max_distance
        if limit is not None and distance > limit + EPSILON:
            continue
        # Strict replacement + registration enumeration gives deterministic
        # first-registered wins on exact ties without extra bookkeeping.
        if best_target_id is None or distance < best_target_distance:
            best_target_id = target.target_id
            best_target_distance = distance

    best_occluder_id: Optional[str] = None
    best_occluder_distance = float("inf")
    if occluders:
        for occluder in occluders:
            distance = ray_sphere_entry(
                ray.origin, ray.direction, occluder.center, occluder.radius)
            if distance is None:
                continue
            if best_occluder_id is None or distance < best_occluder_distance:
                best_occluder_id = occluder.occluder_id
                best_occluder_distance = distance

    if best_target_id is None:
        if candidate_count == 0:
            return Decision(None, REASON_NO_CANDIDATE, None)
        if best_occluder_id is not None:
            return Decision(None, REASON_OCCLUDED, None,
                            best_occluder_id, best_occluder_distance)
        return Decision(None, REASON_NO_HIT, None)
    if (best_occluder_id is not None
            and best_occluder_distance < best_target_distance):
        return Decision(None, REASON_OCCLUDED, None,
                        best_occluder_id, best_occluder_distance)
    return Decision(best_target_id, REASON_SELECTED, best_target_distance)


def select_interaction_target(ray: Ray,
                              targets: Sequence[InteractionTarget],
                              occluders: Sequence[Occluder] = (),
                              max_distance: Optional[float] = None,
                              frame: Optional[int] = None,
                              log: Optional[SelectionLog] = None
                              ) -> SelectionResult:
    """Select the nearest visible, in-range interactable on ``ray``.

    This is the production per-frame entry point for the analytic model.
    The Panda3D system instead drives real collision solids and routes
    their entries through :func:`resolve_hits`; both share the same rule.
    """
    if not isinstance(ray, Ray):
        ray = Ray(ray[0], ray[1])

    candidate_count = 0
    hits = []

    for index, target in enumerate(targets):
        if not target.visible or not target.enabled:
            continue
        candidate_count += 1
        distance = ray_sphere_entry(
            ray.origin, ray.direction, target.center, target.radius)
        if distance is None:
            continue
        limit = target.max_distance
        if limit is None:
            limit = max_distance
        if not _within_range(distance, limit):
            continue
        order = target.order if target.order is not None else index
        hits.append(RayHit(
            target_id=target.target_id,
            distance=distance,
            point=ray.point_at(distance),
            kind=KIND_INTERACTABLE,
            order=order))

    for index, occluder in enumerate(occluders):
        distance = ray_sphere_entry(
            ray.origin, ray.direction, occluder.center, occluder.radius)
        if distance is None:
            continue
        hits.append(RayHit(
            target_id=occluder.occluder_id,
            distance=distance,
            point=ray.point_at(distance),
            kind=KIND_OCCLUDER,
            order=OCCLUDER_ORDER_OFFSET + index))

    if candidate_count == 0:
        result = SelectionResult(
            selected_id=None, reason=REASON_NO_CANDIDATE, ray=ray,
            frame=frame)
    else:
        result = resolve_hits(ray, hits, frame=frame)
        if result.reason == REASON_NO_HIT and hits:
            # Every interactable hit was out of its personal/range limit.
            result = SelectionResult(
                selected_id=None, reason=REASON_OUT_OF_RANGE, ray=ray,
                hits=result.hits, target_hits=result.target_hits,
                frame=frame)

    if log is not None:
        log.record(result)
    return result


def select_legacy_target(ray: Ray,
                         targets: Sequence[InteractionTarget],
                         max_distance: Optional[float] = None
                         ) -> Optional[str]:
    """Pre-fix per-frame judgment that reproduces the reported bug.

    The old implementation scanned the registered interactables in
    registration order and kept the *farthest* ray hit (equivalently the
    last entry of an unsorted collision queue).  With two or ten
    overlapping objects on the same sight line the distant object wins and
    the player must reposition to reach the one under the crosshair/feet.

    This is the output-matched id baseline for the ``1.05x`` per-frame
    budget (paired with :func:`select_nearest_id`) and a regression
    witness; production code uses :func:`select_interaction_target` or
    :func:`decide`.
    """
    return select_legacy_decision(ray, targets, max_distance).selected_id


def select_nearest_id(ray: Ray,
                     targets: Sequence[InteractionTarget],
                     max_distance: Optional[float] = None) -> Optional[str]:
    """Lean corrected query: id of the nearest visible in-range target.

    Same single ray/sphere scan and output shape as
    :func:`select_legacy_target`; only the selection rule changes to the
    nearest hit.  Exact-distance ties go to the first registered target.
    This is the kernel the performance gate compares against the legacy
    scan so the measured ratio isolates the fix's overhead.
    """
    if not isinstance(ray, Ray):
        ray = Ray(ray[0], ray[1])

    selected_id: Optional[str] = None
    nearest_distance = float("inf")
    for target in targets:
        if not target.visible or not target.enabled:
            continue
        distance = ray_sphere_entry(
            ray.origin, ray.direction, target.center, target.radius)
        if distance is None:
            continue
        limit = (target.max_distance
                 if target.max_distance is not None else max_distance)
        if limit is not None and distance > limit + EPSILON:
            continue
        if selected_id is None or distance < nearest_distance:
            selected_id = target.target_id
            nearest_distance = distance
    return selected_id


def select_legacy_decision(ray: Ray,
                           targets: Sequence[InteractionTarget],
                           max_distance: Optional[float] = None
                           ) -> Decision:
    """Full per-frame result of the pre-fix scan (performance baseline).

    This is the output-matched counterpart of :func:`decide`: it runs the
    same single ray/sphere test per candidate and returns a
    :class:`Decision`, but keeps the *farthest* hit (the reported bug).
    Benchmarks compare ``decide`` against this function so the measured
    ratio isolates the selection-rule change rather than result wrapping.
    """
    if not isinstance(ray, Ray):
        ray = Ray(ray[0], ray[1])

    selected_id: Optional[str] = None
    farthest_distance = -1.0

    for target in targets:
        if not target.visible or not target.enabled:
            continue
        distance = ray_sphere_entry(
            ray.origin, ray.direction, target.center, target.radius)
        if distance is None:
            continue
        limit = (target.max_distance
                 if target.max_distance is not None else max_distance)
        if limit is not None and distance > limit + EPSILON:
            continue
        # Bug: reversed nearest comparison -- the farther hit overwrites.
        if selected_id is None or distance >= farthest_distance:
            selected_id = target.target_id
            farthest_distance = distance

    if selected_id is None:
        return Decision(None, REASON_NO_HIT, None)
    return Decision(selected_id, REASON_SELECTED, farthest_distance)


def nearest_target_from_hits(hits: Iterable[RayHit]) -> Optional[RayHit]:
    """Return the nearest interactable hit from an arbitrary hit sequence.

    Convenience helper for callers that already have ordered/unordered
    :class:`RayHit` lists and only need the closest interactable.
    """
    candidates = [hit for hit in hits
                  if hit.kind == KIND_INTERACTABLE]
    if not candidates:
        return None
    return min(candidates, key=lambda hit: (hit.distance, hit.order))
