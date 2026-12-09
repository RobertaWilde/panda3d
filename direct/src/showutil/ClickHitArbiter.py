"""Click hit arbitration for Panda3D input systems.

The input system calls :class:`ClickHitArbiter.resolve` with the current
visual hit surfaces and the pointer position.  The arbiter selects the surface
with the largest visual order; Panda's ``MouseWatcherRegion`` uses the same
convention (larger ``sort`` is nearer the viewer).  Opacity is not treated as
hit transparency: a semi-transparent top button still owns the click.

The hot path is a streaming one-pass selector.  It keeps only the current
winner, so arbitration memory does not grow with the number of open panels.
The only retained cross-click state is a bounded click-id ring and a bounded
recent-rejection ring.

Typical scene input integration::

    from direct.showutil.ClickHitArbiter import PandaClickGate

    gate = PandaClickGate(base.mouseWatcherNode)

    def on_photo_click():
        result = gate.consume()
        if result.decision.accepted:
            return  # A visible UI surface owns this click.
        take_photo()      # Existing scene picking / photo task.

    base.accept('mouse1', on_photo_click)
"""

from collections import OrderedDict, deque
from collections.abc import Mapping
import math
import threading
from typing import Any, Callable, Dict, Iterable, NamedTuple, Optional, Sequence, Tuple


__all__ = [
    "DEFAULT_VIEWPORT",
    "DEFAULT_DEDUPE_CAPACITY",
    "DEFAULT_REJECTION_HISTORY",
    "REASON_HIT",
    "REASON_INVALID_COORDINATE",
    "REASON_OUT_OF_BOUNDS",
    "REASON_INVALID_VIEWPORT",
    "REASON_INVALID_FRAME",
    "REASON_INVALID_CANDIDATES",
    "REASON_CANDIDATE_CHANGED",
    "REASON_NO_HIT",
    "REASON_DUPLICATE_CLICK",
    "REASON_TARGET_DESTROYED",
    "REASON_CALLBACK_ERROR",
    "REASON_NO_HANDLER",
    "REASON_DISPOSED",
    "ClickHitArbitrationError",
    "InvalidClickCoordinateError",
    "InvalidHitFrameError",
    "HitSurface",
    "Decision",
    "DispatchResult",
    "ArbiterStats",
    "ClickHitArbiter",
    "PandaClickGate",
    "make_surface",
    "normalize_frame",
    "normalize_viewport",
    "arbitrate_hits",
    "select_topmost",
    "surfaces_from_mouse_watcher",
    "build_scene_click_guard",
]


DEFAULT_VIEWPORT: Tuple[float, float, float, float] = (-1.0, 1.0, -1.0, 1.0)
DEFAULT_DEDUPE_CAPACITY = 512
DEFAULT_REJECTION_HISTORY = 32

REASON_HIT = "hit"
REASON_INVALID_COORDINATE = "invalid-coordinate"
REASON_OUT_OF_BOUNDS = "out-of-bounds"
REASON_INVALID_VIEWPORT = "invalid-viewport"
REASON_INVALID_FRAME = "invalid-frame"
REASON_INVALID_CANDIDATES = "invalid-candidates"
REASON_CANDIDATE_CHANGED = "candidate-snapshot-changed"
REASON_NO_HIT = "no-hit"
REASON_DUPLICATE_CLICK = "duplicate-click"
REASON_TARGET_DESTROYED = "target-destroyed"
REASON_CALLBACK_ERROR = "callback-error"
REASON_NO_HANDLER = "no-handler"
REASON_DISPOSED = "arbiter-disposed"


class ClickHitArbitrationError(ValueError):
    """Base class for programmer-facing arbitration configuration errors."""


class InvalidClickCoordinateError(ClickHitArbitrationError):
    """A coordinate could not be converted to a finite number."""


class InvalidHitFrameError(ClickHitArbitrationError):
    """A hit frame does not contain four finite, ordered bounds."""


class HitSurface(NamedTuple):
    """One visually ordered rectangular hit surface.

    ``frame`` is ``(left, right, bottom, top)`` in the same coordinate space
    as the click.  Larger ``order`` wins.  ``sequence`` breaks ties for equal
    orders and equal areas; larger sequence wins.
    """

    id: Any
    frame: Tuple[float, float, float, float]
    order: int = 0
    depth: int = 0
    active: bool = True
    alpha: float = 1.0
    sequence: int = 0
    on_click: Optional[Callable[["Decision", Any], None]] = None
    is_alive: Optional[Callable[[], bool]] = None
    metadata: Any = None


class Decision(NamedTuple):
    """The observable result of one arbitration."""

    accepted: bool
    reason: str
    x: Any
    y: Any
    hit_id: Any = None
    order: int = 0
    frame: Optional[Tuple[float, float, float, float]] = None
    target: Any = None
    details: Optional[Dict[str, Any]] = None


class DispatchResult(NamedTuple):
    """The arbitration decision plus whether its winner callback ran."""

    decision: Decision
    delivered: bool
    duplicate: bool = False
    error: Optional[str] = None


class ArbiterStats:
    """Small counters used to make rejected clicks observable."""

    __slots__ = (
        "decisions",
        "hits",
        "rejections",
        "duplicates",
        "destroyed_rejections",
        "callback_errors",
        "listener_errors",
    )

    def __init__(self) -> None:
        self.decisions = 0
        self.hits = 0
        self.rejections = 0
        self.duplicates = 0
        self.destroyed_rejections = 0
        self.callback_errors = 0
        self.listener_errors = 0

    def as_dict(self) -> Dict[str, int]:
        return {name: getattr(self, name) for name in self.__slots__}

    def reset(self) -> None:
        for name in self.__slots__:
            setattr(self, name, 0)


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _integer_value(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    number = _finite_number(value)
    if number is None:
        raise ClickHitArbitrationError("order/depth must be an integer or finite number")
    return int(number)


def normalize_frame(frame: Any) -> Tuple[float, float, float, float]:
    """Validate and normalize ``(left, right, bottom, top)``."""

    source = frame
    getter = getattr(frame, "get_frame", None)
    if callable(getter):
        source = getter()

    try:
        left = _finite_number(source[0])
        right = _finite_number(source[1])
        bottom = _finite_number(source[2])
        top = _finite_number(source[3])
    except (TypeError, IndexError, KeyError):
        raise InvalidHitFrameError("frame must contain four bounds")

    try:
        source_length = len(source)
    except TypeError:
        source_length = 4
    if source_length != 4 or None in (left, right, bottom, top):
        raise InvalidHitFrameError("frame must contain exactly four finite bounds")
    if left > right or bottom > top:
        raise InvalidHitFrameError("frame must satisfy left <= right and bottom <= top")
    return (left, right, bottom, top)


def normalize_viewport(viewport: Any) -> Tuple[float, float, float, float]:
    frame = normalize_frame(viewport)
    return frame


def make_surface(
    surface_id: Any,
    frame: Any,
    *,
    order: Any = 0,
    depth: Any = 0,
    active: Any = True,
    alpha: Any = 1.0,
    sequence: Any = 0,
    on_click: Optional[Callable[["Decision", Any], None]] = None,
    is_alive: Optional[Callable[[], bool]] = None,
    metadata: Any = None,
) -> HitSurface:
    """Create a validated :class:`HitSurface`."""

    alpha_value = _finite_number(alpha)
    if alpha_value is None or alpha_value < 0.0 or alpha_value > 1.0:
        alpha_value = 1.0
    return HitSurface(
        id=surface_id,
        frame=normalize_frame(frame),
        order=_integer_value(order),
        depth=_integer_value(depth),
        active=bool(active),
        alpha=alpha_value,
        sequence=_integer_value(sequence),
        on_click=on_click,
        is_alive=is_alive,
        metadata=metadata,
    )


def _read_attribute(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        try:
            value = getattr(obj, name)
        except AttributeError:
            continue
        except Exception:
            continue
        if callable(value):
            try:
                return value()
            except TypeError:
                return value
            except Exception:
                continue
        return value
    return default


def _as_surface(candidate: Any, index: int) -> Optional[HitSurface]:
    if candidate is None:
        return None
    if isinstance(candidate, HitSurface):
        return candidate

    if isinstance(candidate, Mapping):
        data = candidate
        frame = data.get("frame", data.get("bounds", data.get("rect")))
        surface_id = data.get("id", data.get("hit_id", data.get("name", f"surface-{index}")))
        order = data.get("order", data.get("sort", data.get("visual_order", 0)))
        depth = data.get("depth", data.get("layer_depth", 0))
        active = data.get("active", data.get("enabled", True))
        alpha = data.get("alpha", data.get("opacity", 1.0))
        sequence = data.get("sequence", data.get("sequence_index", index))
        on_click = data.get("on_click")
        is_alive = data.get("is_alive")
        metadata = data.get("metadata")
    else:
        frame = _read_attribute(candidate, ("frame", "get_frame", "getFrame", "bounds", "rect"))
        surface_id = _read_attribute(
            candidate, ("id", "hit_id", "guiId", "gui_id", "name", "getName"), f"surface-{index}"
        )
        order = _read_attribute(
            candidate,
            ("order", "sort", "get_sort", "getSort", "visual_order", "z_order"),
            0,
        )
        depth = _read_attribute(candidate, ("depth", "layer_depth", "hierarchy_depth"), 0)
        active = _read_attribute(candidate, ("active", "get_active", "getActive", "enabled"), True)
        alpha = _read_attribute(candidate, ("alpha", "opacity"), 1.0)
        sequence = _read_attribute(
            candidate,
            ("sequence", "sequence_index", "insertion_order"),
            index,
        )
        on_click = getattr(candidate, "on_click", None) or getattr(candidate, "onClick", None)
        alive_checker = getattr(candidate, "is_alive", None) or getattr(candidate, "isAlive", None)
        if not callable(alive_checker):
            alive_value = getattr(candidate, "alive", None)
            if alive_value is not None and not callable(alive_value):
                alive_checker = lambda candidate=candidate: bool(getattr(candidate, "alive", True))
            elif (
                getattr(candidate, "destroyed", False)
                or callable(getattr(candidate, "isEmpty", None))
                or callable(getattr(candidate, "is_empty", None))
            ):
                alive_checker = lambda candidate=candidate: target_is_alive(candidate)
            else:
                alive_checker = None
        metadata = candidate

    return make_surface(
        surface_id,
        frame,
        order=order,
        depth=depth,
        active=active,
        alpha=alpha,
        sequence=sequence,
        on_click=on_click,
        is_alive=alive_checker if callable(alive_checker) else None,
        metadata=metadata,
    )


def _point_in_viewport(
    x: Any,
    y: Any,
    viewport: Any,
) -> Tuple[Optional[float], Optional[float], Optional[Tuple[float, float, float, float]], str]:
    if isinstance(x, float):
        px = x if math.isfinite(x) else None
    else:
        px = _finite_number(x)
    if isinstance(y, float):
        py = y if math.isfinite(y) else None
    else:
        py = _finite_number(y)
    if px is None or py is None:
        return None, None, None, REASON_INVALID_COORDINATE
    if (
        isinstance(viewport, tuple)
        and len(viewport) == 4
        and all(isinstance(value, float) for value in viewport)
    ):
        bounds = viewport
    else:
        try:
            bounds = normalize_viewport(viewport)
        except ClickHitArbitrationError:
            return px, py, None, REASON_INVALID_VIEWPORT
    left, right, bottom, top = bounds
    if px < left or px > right or py < bottom or py > top:
        return px, py, bounds, REASON_OUT_OF_BOUNDS
    return px, py, bounds, REASON_HIT


def arbitrate_hits(
    candidates: Iterable[Any],
    x: Any,
    y: Any,
    viewport: Any = DEFAULT_VIEWPORT,
) -> Decision:
    """Return the topmost hit for ``(x, y)`` without mutating candidates."""

    px, py, bounds, coordinate_reason = _point_in_viewport(x, y, viewport)
    if coordinate_reason == REASON_INVALID_COORDINATE:
        return Decision(False, REASON_INVALID_COORDINATE, x, y, details={"x": x, "y": y})
    if coordinate_reason == REASON_INVALID_VIEWPORT:
        return Decision(False, REASON_INVALID_VIEWPORT, x, y, details={"viewport": viewport})
    if coordinate_reason == REASON_OUT_OF_BOUNDS:
        return Decision(False, REASON_OUT_OF_BOUNDS, x, y, frame=bounds)

    assert px is not None and py is not None and bounds is not None

    try:
        iterator = iter(candidates)
    except TypeError:
        return Decision(False, REASON_INVALID_CANDIDATES, x, y)

    best: Optional[HitSurface] = None
    best_order = 0
    best_area = 0.0
    best_sequence = 0
    invalid_candidates = 0

    try:
        for index, candidate in enumerate(iterator):
            try:
                if isinstance(candidate, HitSurface):
                    surface = candidate
                elif candidate is None:
                    continue
                else:
                    surface = _as_surface(candidate, index)
            except ClickHitArbitrationError:
                invalid_candidates += 1
                continue
            except Exception:
                invalid_candidates += 1
                continue

            if surface is None or not surface.active:
                continue

            left, right, bottom, top = surface.frame
            if px < left or px > right or py < bottom or py > top:
                continue

            area = (right - left) * (top - bottom)
            order = surface.order
            sequence = surface.sequence
            if (
                best is None
                or order > best_order
                or (
                    order == best_order
                    and (area < best_area or (area == best_area and sequence > best_sequence))
                )
            ):
                best = surface
                best_order = order
                best_area = area
                best_sequence = sequence
    except RuntimeError:
        return Decision(
            False,
            REASON_CANDIDATE_CHANGED,
            x,
            y,
            details={"invalid_candidates": invalid_candidates},
        )

    if best is None:
        reason = REASON_INVALID_FRAME if invalid_candidates else REASON_NO_HIT
        return Decision(
            False,
            reason,
            x,
            y,
            details={"invalid_candidates": invalid_candidates},
        )

    return Decision(
        True,
        REASON_HIT,
        x,
        y,
        hit_id=best.id,
        order=best.order,
        frame=best.frame,
        target=best,
    )


def select_topmost(
    candidates: Iterable[Any],
    x: Any,
    y: Any,
    viewport: Any = DEFAULT_VIEWPORT,
) -> Optional[Any]:
    """Return the winning target, or ``None`` when no valid hit exists."""

    decision = arbitrate_hits(candidates, x, y, viewport)
    return decision.target if decision.accepted else None


def target_is_alive(target: Any) -> bool:
    """Check common widget/object destruction protocols defensively."""

    if target is None:
        return False

    checker = getattr(target, "is_alive", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False

    alive = getattr(target, "alive", None)
    if alive is not None and not callable(alive):
        try:
            if not bool(alive):
                return False
        except Exception:
            return False

    if getattr(target, "destroyed", False):
        return False

    is_empty = getattr(target, "isEmpty", None) or getattr(target, "is_empty", None)
    if callable(is_empty):
        try:
            return not bool(is_empty())
        except Exception:
            return False

    return True


class ClickHitArbiter:
    """Thread-safe arbitration and one-shot dispatch façade.

    Candidate sequences are supplied per call.  The arbiter does not retain
    the visual hierarchy, so its arbitration index is the scalar winner
    state inside :func:`arbitrate_hits`.
    """

    def __init__(
        self,
        *,
        viewport: Any = DEFAULT_VIEWPORT,
        dedupe_capacity: int = DEFAULT_DEDUPE_CAPACITY,
        rejection_history: int = DEFAULT_REJECTION_HISTORY,
        rejection_listener: Optional[Callable[[Decision], None]] = None,
        strict_callbacks: bool = False,
    ) -> None:
        self.viewport = normalize_viewport(viewport)
        self.dedupe_capacity = max(0, int(dedupe_capacity))
        self.rejection_history_size = max(0, int(rejection_history))
        self.rejection_listener = rejection_listener
        self.strict_callbacks = bool(strict_callbacks)
        self.stats = ArbiterStats()
        self.last_rejection: Optional[Decision] = None
        self.recent_rejections: deque = deque(maxlen=self.rejection_history_size)
        self._seen_clicks: "OrderedDict[Any, None]" = OrderedDict()
        self._lock = threading.RLock()
        self._disposed = False

    def resolve(
        self,
        candidates: Iterable[Any],
        x: Any,
        y: Any,
        viewport: Any = None,
    ) -> Decision:
        effective_viewport = self.viewport if viewport is None else viewport
        if viewport is None and isinstance(candidates, (list, tuple)):
            try:
                return self._resolve_surfaces(candidates, x, y)
            except (AttributeError, TypeError, IndexError, KeyError):
                return arbitrate_hits(candidates, x, y, effective_viewport)
        return arbitrate_hits(candidates, x, y, effective_viewport)

    def _resolve_surfaces(self, candidates: Iterable[HitSurface], x: Any, y: Any) -> Decision:
        if isinstance(x, float):
            if not math.isfinite(x):
                return Decision(False, REASON_INVALID_COORDINATE, x, y)
            px = x
        else:
            px = _finite_number(x)
            if px is None:
                return Decision(False, REASON_INVALID_COORDINATE, x, y)
        if isinstance(y, float):
            if not math.isfinite(y):
                return Decision(False, REASON_INVALID_COORDINATE, x, y)
            py = y
        else:
            py = _finite_number(y)
            if py is None:
                return Decision(False, REASON_INVALID_COORDINATE, x, y)

        left_bound, right_bound, bottom_bound, top_bound = self.viewport
        if px < left_bound or px > right_bound or py < bottom_bound or py > top_bound:
            return Decision(False, REASON_OUT_OF_BOUNDS, x, y, frame=self.viewport)

        best: Optional[HitSurface] = None
        best_order = 0
        best_area = 0.0
        best_sequence = 0
        for surface in candidates:
            if not surface.active:
                continue
            left, right, bottom, top = surface.frame
            if px < left or px > right or py < bottom or py > top:
                continue
            order = surface.order
            if best is None or order > best_order:
                best = surface
                best_order = order
                best_area = (right - left) * (top - bottom)
                best_sequence = surface.sequence
            elif order == best_order:
                area = (right - left) * (top - bottom)
                sequence = surface.sequence
                if area < best_area or (area == best_area and sequence > best_sequence):
                    best = surface
                    best_area = area
                    best_sequence = sequence

        if best is None:
            return Decision(False, REASON_NO_HIT, x, y)
        return Decision(
            True,
            REASON_HIT,
            x,
            y,
            hit_id=best.id,
            order=best.order,
            frame=best.frame,
            target=best,
        )

    adjudicate = resolve

    def reset_observability(self) -> None:
        with self._lock:
            self.stats.reset()
            self.last_rejection = None
            self.recent_rejections.clear()

    def dispose(self) -> None:
        with self._lock:
            self._disposed = True
            self._seen_clicks.clear()
            self.recent_rejections.clear()
            self.last_rejection = None

    def close(self) -> None:
        self.dispose()

    def __enter__(self) -> "ClickHitArbiter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.dispose()

    def _record_rejection(self, decision: Decision) -> None:
        with self._lock:
            self.stats.rejections += 1
            self.last_rejection = decision
            self.recent_rejections.append(decision)
            listener = self.rejection_listener
        if listener is None:
            return
        try:
            listener(decision)
        except Exception:
            with self._lock:
                self.stats.listener_errors += 1

    def _admit_click_id(self, click_id: Any) -> bool:
        if click_id is None or self.dedupe_capacity == 0:
            return True
        with self._lock:
            try:
                if click_id in self._seen_clicks:
                    return False
                self._seen_clicks[click_id] = None
                self._seen_clicks.move_to_end(click_id)
                while len(self._seen_clicks) > self.dedupe_capacity:
                    self._seen_clicks.popitem(last=False)
                return True
            except TypeError:
                return True

    def dispatch(
        self,
        candidates: Iterable[Any],
        x: Any,
        y: Any,
        on_hit: Optional[Callable[[Decision, Any], None]] = None,
        click_id: Any = None,
        viewport: Any = None,
    ) -> DispatchResult:
        if self._disposed:
            decision = Decision(False, REASON_DISPOSED, x, y)
            self._record_rejection(decision)
            return DispatchResult(decision, False)

        decision = self.resolve(candidates, x, y, viewport)
        with self._lock:
            self.stats.decisions += 1

        if not decision.accepted:
            self._record_rejection(decision)
            return DispatchResult(decision, False)

        if not self._admit_click_id(click_id):
            with self._lock:
                self.stats.duplicates += 1
            duplicate = decision._replace(reason=REASON_DUPLICATE_CLICK)
            return DispatchResult(duplicate, False, duplicate=True)

        target = decision.target
        if not target_is_alive(target):
            rejected = decision._replace(
                accepted=False,
                reason=REASON_TARGET_DESTROYED,
                target=None,
            )
            with self._lock:
                self.stats.destroyed_rejections += 1
            self._record_rejection(rejected)
            return DispatchResult(rejected, False)

        handler = on_hit
        if handler is None and isinstance(target, HitSurface) and callable(target.on_click):
            handler = target.on_click

        if not callable(handler):
            with self._lock:
                self.stats.hits += 1
            return DispatchResult(decision, False, error=REASON_NO_HANDLER)

        try:
            handler(decision, target)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.stats.callback_errors += 1
            failed = decision._replace(reason=REASON_CALLBACK_ERROR, details={"error": message})
            self._record_rejection(failed)
            if self.strict_callbacks:
                raise
            return DispatchResult(decision, False, error=message)

        with self._lock:
            self.stats.hits += 1
        return DispatchResult(decision, True)


def _sequence_items(
    owner: Any,
    count_names: Sequence[str],
    item_names: Sequence[str],
    sequence_names: Sequence[str],
) -> Tuple[Any, ...]:
    count = None
    for name in count_names:
        value = _read_attribute(owner, (name,), None)
        if isinstance(value, int) and value >= 0:
            count = value
            break

    if count is not None:
        items = []
        for index in range(count):
            item = None
            for name in item_names:
                getter = getattr(owner, name, None)
                if callable(getter):
                    try:
                        item = getter(index)
                    except Exception:
                        item = None
                    if item is not None:
                        break
            if item is not None:
                items.append(item)
        return tuple(items)

    for name in sequence_names:
        value = getattr(owner, name, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if isinstance(value, (list, tuple)):
            return tuple(value)
    return ()


def surfaces_from_mouse_watcher(
    watcher: Any,
    *,
    include_inactive: bool = False,
    include_background: bool = False,
) -> Tuple[HitSurface, ...]:
    """Convert a Panda ``MouseWatcher``/group tree into hit surfaces.

    The function uses duck typing so it can also be exercised with lightweight
    test doubles when Panda3D is not installed.
    """

    if watcher is None:
        return ()

    regions = list(_sequence_items(
        watcher,
        ("get_num_regions", "getNumRegions", "num_regions"),
        ("get_region", "getRegion", "region"),
        ("regions", "get_regions", "getRegions"),
    ))
    groups = _sequence_items(
        watcher,
        ("get_num_groups", "getNumGroups", "num_groups"),
        ("get_group", "getGroup", "group"),
        ("groups", "get_groups", "getGroups"),
    )
    for group in groups:
        regions.extend(_sequence_items(
            group,
            ("get_num_regions", "getNumRegions", "num_regions"),
            ("get_region", "getRegion", "region"),
            ("regions", "get_regions", "getRegions"),
        ))

    surfaces = []
    for index, region in enumerate(regions):
        try:
            name = str(_read_attribute(
                region, ("get_name", "getName", "name"), f"mouse-region-{index}"
            ))
            if not include_background and name == "PGMouseWatcherBackground":
                continue
            active_value = _read_attribute(region, ("get_active", "getActive", "active"), True)
            if not include_inactive and not bool(active_value):
                continue
            frame = normalize_frame(_read_attribute(
                region, ("get_frame", "getFrame", "frame"), None
            ))
            order = _integer_value(_read_attribute(
                region, ("get_sort", "getSort", "sort"), 0
            ))
            surfaces.append(make_surface(
                name,
                frame,
                order=order,
                sequence=index,
                active=bool(active_value),
                metadata=region,
            ))
        except Exception:
            continue
    return tuple(surfaces)


class PandaClickGate(ClickHitArbiter):
    """A :class:`ClickHitArbiter` backed by Panda's live MouseWatcher."""

    def __init__(self, mouse_watcher: Any = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.mouse_watcher = mouse_watcher

    def set_mouse_watcher(self, mouse_watcher: Any) -> None:
        self.mouse_watcher = mouse_watcher

    def current_candidates(self, *, include_inactive: bool = False) -> Tuple[HitSurface, ...]:
        watcher = self.mouse_watcher
        node = getattr(watcher, "node", None)
        if callable(node):
            try:
                watcher = node()
            except Exception:
                watcher = node
        return surfaces_from_mouse_watcher(watcher, include_inactive=include_inactive)

    def current_pointer(self) -> Tuple[Any, Any]:
        watcher = self.mouse_watcher
        has_mouse = getattr(watcher, "has_mouse", None) or getattr(watcher, "hasMouse", None)
        if callable(has_mouse):
            try:
                mouse_available = bool(has_mouse())
            except Exception:
                mouse_available = False
            if not mouse_available:
                raise ClickHitArbitrationError("MouseWatcher has no current mouse position")
        mouse = _read_attribute(watcher, ("get_mouse", "getMouse", "mouse"), None)
        if mouse is None:
            raise ClickHitArbitrationError("MouseWatcher has no current mouse position")
        return mouse[0], mouse[1]

    def consume(
        self,
        x: Any = None,
        y: Any = None,
        *,
        click_id: Any = None,
        on_hit: Optional[Callable[[Decision, Any], None]] = None,
    ) -> DispatchResult:
        if x is None or y is None:
            x, y = self.current_pointer()
        return self.dispatch(self.current_candidates(), x, y, on_hit=on_hit, click_id=click_id)

    def install_scene_guard(
        self,
        base: Any,
        scene_callback: Callable[..., Any],
        event: str = "mouse1",
    ) -> Callable[..., Any]:
        """Register a guard that calls ``scene_callback`` only without UI hit."""

        def guarded_click(*args: Any) -> Any:
            result = self.consume()
            if result.decision.accepted:
                return result
            return scene_callback(*args)

        accept = getattr(base, "accept", None)
        if callable(accept):
            accept(event, guarded_click)
        return guarded_click


def build_scene_click_guard(
    base: Any,
    scene_callback: Callable[..., Any],
    gate: Optional[PandaClickGate] = None,
    event: str = "mouse1",
) -> Tuple[Callable[..., Any], PandaClickGate]:
    """Create a scene-click wrapper and optionally register it on ``base``."""

    if gate is None:
        watcher = getattr(base, "mouseWatcherNode", None) or getattr(base, "mouseWatcher", None)
        gate = PandaClickGate(watcher)
    guard = gate.install_scene_guard(base, scene_callback, event=event)
    return guard, gate
