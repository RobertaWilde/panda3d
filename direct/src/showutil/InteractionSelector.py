"""Panda3D integration for overlap-aware interaction target selection.

This module connects the engine-independent rule in
:mod:`showutil.InteractionSelectionMath` to Panda3D's collision system:

* one ``CollisionRay`` is cast every frame along the exact sight line
  (camera through the mouse/reticle via ``CollisionRay.setFromLens``, or
  an explicit world ray);
* a single ``CollisionTraverser`` + ``CollisionHandlerQueue`` collects all
  ray hits and ``sortEntries()`` orders them front-to-back using the real
  engine distances;
* registered interactables are tagged with their id on their
  ``CollisionNode`` paths, so each entry maps back to its interactable;
  every other collision hit is treated as a line-of-sight occluder;
* the shared kernel picks the nearest visible surface: the nearest
  interactable wins, and a closer non-interactable collider blocks the
  sight line.

The selector owns its own traverser and ray collider, so it does not
interfere with other collision systems (character controllers, camera
collision, ...).  It is driven per frame from a task or called directly
and exposes :meth:`activate` for the interaction key.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

from panda3d.core import (
    BitMask32,
    CollisionHandlerQueue,
    CollisionNode,
    CollisionRay,
    CollisionTraverser,
    LensNode,
    NodePath,
    Point3,
    Vec3,
)

try:  # Source-tree / test-bootstrap layout: ``direct/src`` on sys.path.
    from showutil.InteractionSelectionMath import (
        KIND_INTERACTABLE,
        KIND_OCCLUDER,
        OCCLUDER_ORDER_OFFSET,
        Ray,
        RayHit,
        SelectionLog,
        SelectionResult,
        decide_hits,
    )
except ImportError:  # Installed package layout: ``direct.showutil``.
    from direct.showutil.InteractionSelectionMath import (  # type: ignore
        KIND_INTERACTABLE,
        KIND_OCCLUDER,
        OCCLUDER_ORDER_OFFSET,
        Ray,
        RayHit,
        SelectionLog,
        SelectionResult,
        decide_hits,
    )

#: Messenger event sent with ``(selected_id_or_None, result)`` when the
#: chosen target changes between frames.
EVENT_TARGET_CHANGED = "interaction-target-changed"
#: Messenger event sent with the activated target id.
EVENT_ACTIVATED = "interaction-activated"
#: Messenger event sent with ``(blocker_id, result)`` when sight is blocked.
EVENT_BLOCKED = "interaction-blocked"

#: Tag placed on every collision NodePath belonging to an interactable.
TAG_INTERACTION_ID = "interaction-id"
#: Tag placed on collision NodePaths explicitly registered as occluders.
TAG_OCCLUDER = "interaction-occluder"

ChangeCallback = Callable[[Optional[str], SelectionResult], None]
ActionCallback = Callable[[], None]


class Interactable:
    """A registered interaction target."""

    __slots__ = (
        "target_id", "node_path", "collision_paths", "action",
        "enabled", "data", "order",
    )

    def __init__(self,
                 target_id: str,
                 node_path: NodePath,
                 collision_paths: Sequence[NodePath],
                 action: Optional[ActionCallback],
                 enabled: bool,
                 data: object,
                 order: int):
        self.target_id = target_id
        self.node_path = node_path
        self.collision_paths = list(collision_paths)
        self.action = action
        self.enabled = enabled
        self.data = data
        self.order = order

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)


class InteractionSelector:
    """Per-frame ray-cast selector that always picks the nearest visible
    interactable on the actual sight line."""

    def __init__(self,
                 root: Optional[NodePath] = None,
                 *,
                 messenger: object = None,
                 max_distance: Optional[float] = None,
                 collide_mask: Optional[BitMask32] = None,
                 history_capacity: int = 120,
                 name: str = "interactionSelector"):
        self.root = root
        self.messenger = messenger
        self.max_distance = max_distance
        self.name = name

        self._traverser = CollisionTraverser(name + "-traverser")
        self._queue = CollisionHandlerQueue()

        self._ray_solid = CollisionRay(Point3(0.0, 0.0, 0.0),
                                       Vec3(0.0, 1.0, 0.0))
        self._picker_node = CollisionNode(name + "-ray")
        # The probe node itself must never be counted as scene geometry.
        self._picker_node.set_into_collide_mask(BitMask32.all_off())
        self._picker_node.add_solid(self._ray_solid)
        if collide_mask is not None:
            # Matched against the into_collide_mask of scene colliders.
            self._picker_node.set_from_collide_mask(collide_mask)

        self._picker_np = NodePath(self._picker_node)
        self._traverser.add_collider(self._picker_np, self._queue)
        self._picker_parent: Optional[NodePath] = None

        self._interactables: Dict[str, Interactable] = {}
        self._occluder_ids = set()
        self._order_counter = 0

        self.frame = 0
        self.last_result: Optional[SelectionResult] = None
        self.history = SelectionLog(capacity=history_capacity)
        self._change_listeners: List[ChangeCallback] = []

        self._ray = Ray((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self._previous_selected_id: Optional[str] = None
        self._previous_blocked = False

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self,
                 target: NodePath,
                 target_id: Optional[str] = None,
                 *,
                 action: Optional[ActionCallback] = None,
                 data: object = None,
                 enabled: bool = True) -> Interactable:
        """Register a NodePath as an interactable.

        ``target`` may itself be the ``CollisionNode`` NodePath or any
        ancestor whose ``**/+CollisionNode`` descendants provide the ray
        proxies.  Every such collision path is tagged so queue entries can
        be mapped back to this target.
        """
        if not isinstance(target, NodePath):
            raise TypeError("register() expects a NodePath")

        if target_id is None:
            target_id = target.get_name() or f"interactable-{self._order_counter}"
        target_id = self._unique_id(target_id)

        collision_paths = self._collect_collision_paths(target)
        for collision_path in collision_paths:
            collision_path.setTag(TAG_INTERACTION_ID, target_id)
            collision_path.clearTag(TAG_OCCLUDER)

        interactable = Interactable(
            target_id=target_id,
            node_path=target,
            collision_paths=collision_paths,
            action=action,
            enabled=enabled,
            data=data,
            order=self._order_counter,
        )
        self._order_counter += 1
        self._interactables[target_id] = interactable
        return interactable

    def register_occluder(self,
                          node_path: NodePath,
                          occluder_id: Optional[str] = None) -> str:
        """Register scene geometry as an explicit sight blocker.

        Any collision hit that is not tagged as an interactable is already
        treated as an occluder, so this is only needed to give blockers a
        stable id for telemetry/events.
        """
        if occluder_id is None:
            occluder_id = node_path.get_name() or f"occluder-{self._order_counter}"
        if occluder_id in self._occluder_ids:
            base = occluder_id
            suffix = 2
            while f"{base}-{suffix}" in self._occluder_ids:
                suffix += 1
            occluder_id = f"{base}-{suffix}"
        self._occluder_ids.add(occluder_id)
        for collision_path in self._collect_collision_paths(node_path):
            collision_path.setTag(TAG_OCCLUDER, occluder_id)
            collision_path.clearTag(TAG_INTERACTION_ID)
        return occluder_id

    def unregister(self, target_id: str) -> None:
        """Remove an interactable (its collision tags are left in place but
        no longer map to a registered action)."""
        self._interactables.pop(target_id, None)

    def get_interactable(self, target_id: str) -> Optional[Interactable]:
        return self._interactables.get(target_id)

    def add_change_listener(self, callback: ChangeCallback) -> None:
        self._change_listeners.append(callback)

    # ------------------------------------------------------------------
    # Ray configuration
    # ------------------------------------------------------------------

    def set_world_ray(self,
                      origin: Sequence[float],
                      direction: Sequence[float]) -> None:
        """Point the probe at a ray expressed in the traversal-root space."""
        parent = self._require_root()
        self._attach_picker(parent)
        self._ray_solid.setOrigin(float(origin[0]), float(origin[1]),
                                  float(origin[2]))
        dx, dy, dz = self._normalized(direction)
        self._ray_solid.setDirection(dx, dy, dz)
        self._ray = Ray((float(origin[0]), float(origin[1]),
                         float(origin[2])), (dx, dy, dz))

    def set_screen_ray(self,
                       camera_node_path: NodePath,
                       mouse_x: float = 0.0,
                       mouse_y: float = 0.0) -> None:
        """Point the probe through a normalized screen point.

        ``(0, 0)`` is the screen center (crosshair); mouse coordinates
        use the usual Panda3D ``-1..1`` range from
        ``MouseWatcherNode.getMouse()``.  The probe is parented to the
        camera so the lens ray is transformed with the camera.

        Accepts either a NodePath wrapping the ``Camera``/``LensNode``
        directly (e.g. a test camera) or the ShowBase camera rig
        (``base.camera``, a ``ModelNode`` whose child ``base.cam`` holds
        the actual camera lens).
        """
        lens_path = camera_node_path
        lens_node = camera_node_path.node()
        if not isinstance(lens_node, LensNode):
            camera_child = camera_node_path.find("**/+Camera")
            if camera_child.isEmpty():
                raise TypeError(
                    "set_screen_ray() expects a Camera NodePath or a "
                    "ShowBase camera rig containing a Camera")
            lens_path = camera_child
            lens_node = camera_child.node()

        self._attach_picker(lens_path)
        self._ray_solid.setFromLens(lens_node, float(mouse_x), float(mouse_y))
        origin = self._ray_solid.getOrigin()
        direction = self._ray_solid.getDirection()
        self._ray = Ray((origin.getX(), origin.getY(), origin.getZ()),
                        (direction.getX(), direction.getY(),
                         direction.getZ()))

    # ------------------------------------------------------------------
    # Per-frame judgment
    # ------------------------------------------------------------------

    def update(self, frame: Optional[int] = None) -> SelectionResult:
        """Run one collision pass and resolve the interaction target."""
        root = self._require_root()
        if frame is None:
            self.frame += 1
            frame = self.frame
        else:
            self.frame = int(frame)

        self._queue.clearEntries()
        self._traverser.traverse(root)
        self._queue.sortEntries()

        hits: List[RayHit] = []
        for index in range(self._queue.getNumEntries()):
            entry = self._queue.getEntry(index)
            into_path = entry.getIntoNodePath()
            interaction_id = into_path.getTag(TAG_INTERACTION_ID)
            occluder_id = into_path.getTag(TAG_OCCLUDER)

            if interaction_id:
                interactable = self._interactables.get(interaction_id)
                if (interactable is not None
                        and (not interactable.enabled
                             or self._is_logically_hidden(
                                 interactable.node_path))):
                    continue
                kind = KIND_INTERACTABLE
                hit_id = interaction_id
                order = (interactable.order if interactable is not None
                         else index)
            elif occluder_id:
                kind = KIND_OCCLUDER
                hit_id = occluder_id
                order = OCCLUDER_ORDER_OFFSET + index
            else:
                # Unregistered collision geometry is scene geometry and
                # therefore blocks the sight line.
                kind = KIND_OCCLUDER
                hit_id = into_path.getName() or f"occluder-{index}"
                order = OCCLUDER_ORDER_OFFSET + index

            # One surface query per entry; the distance mirrors
            # CollisionHandlerQueue's front-to-back metric.
            surface = entry.getSurfacePoint(self._picker_np)
            origin = self._ray_solid.getOrigin()
            distance = float((surface - origin).length())
            point = (surface.getX(), surface.getY(), surface.getZ())
            hits.append(RayHit(hit_id, distance, point, kind, order))

        decision = decide_hits(hits, self.max_distance)
        target_hits = tuple(hit for hit in hits
                            if hit.kind == KIND_INTERACTABLE)
        result = SelectionResult(
            selected_id=decision.selected_id,
            reason=decision.reason,
            ray=self._ray,
            hits=tuple(hits),
            target_hits=target_hits,
            blocker_id=decision.blocker_id,
            blocker_distance=decision.blocker_distance,
            frame=frame,
        )
        self.last_result = result
        self.history.record(result)
        self._dispatch_transitions(result)
        return result

    def activate(self, target_id: Optional[str] = None) -> bool:
        """Trigger the currently selected target (or ``target_id``).

        Called from the interaction key binding.  Returns ``True`` when an
        registered interactable action was invoked.
        """
        if target_id is None:
            if self.last_result is None:
                return False
            target_id = self.last_result.selected_id
        if target_id is None:
            return False
        interactable = self._interactables.get(target_id)
        if interactable is None or not interactable.enabled:
            return False
        if interactable.action is not None:
            interactable.action()
        self._send(EVENT_ACTIVATED, target_id)
        return True

    def bind_key(self, messenger: object, key: str = "space") -> None:
        """Bind the interaction key to :meth:`activate` on a messenger."""
        messenger.accept(key, self.activate)

    def destroy(self) -> None:
        try:
            self._traverser.removeCollider(self._picker_np)
        except Exception:
            pass
        self._queue.clearEntries()
        self._interactables.clear()
        self._change_listeners.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _dispatch_transitions(self, result: SelectionResult) -> None:
        selected = result.selected_id
        if selected != self._previous_selected_id:
            self._previous_selected_id = selected
            self._send(EVENT_TARGET_CHANGED, selected, result)
            for callback in list(self._change_listeners):
                callback(selected, result)

        blocked = result.reason == "occluded"
        if blocked and not self._previous_blocked:
            self._send(EVENT_BLOCKED, result.blocker_id, result)
        self._previous_blocked = blocked

    def _send(self, event: str, *args: object) -> None:
        if self.messenger is not None and hasattr(self.messenger, "send"):
            self.messenger.send(event, *args)

    def _require_root(self) -> NodePath:
        if self.root is not None:
            return self.root
        import builtins
        render = getattr(builtins, "render", None)
        if isinstance(render, NodePath):
            self.root = render
            return render
        raise RuntimeError(
            "InteractionSelector has no root NodePath; pass root=... "
            "to the constructor or call set_world_ray after attaching.")

    def _attach_picker(self, parent: NodePath) -> None:
        if self._picker_parent is not parent:
            self._picker_np.reparentTo(parent)
            self._picker_np.setPos(0.0, 0.0, 0.0)
            self._picker_np.setHpr(0.0, 0.0, 0.0)
            self._picker_parent = parent

    @staticmethod
    def _collect_collision_paths(target: NodePath) -> List[NodePath]:
        if isinstance(target.node(), CollisionNode):
            return [target]
        matches = target.findAllMatches("**/+CollisionNode")
        return [matches.getPath(index)
                for index in range(matches.getNumPaths())]

    @staticmethod
    def _is_logically_hidden(node_path: NodePath) -> bool:
        """Whether a registered object is removed from normal sight.

        ``CollisionNode`` probes are created overall-hidden because they
        carry no visible geometry; their availability is controlled via
        ``Interactable.enabled``.  Regular object roots respect
        ``hide()``/``stash()`` on themselves or any ancestor.
        """
        if node_path.isEmpty():
            return True
        if isinstance(node_path.node(), CollisionNode):
            return False
        return bool(node_path.isHidden() or node_path.isStashed())

    @staticmethod
    def _normalized(direction: Sequence[float]) -> tuple:
        length = math.sqrt(direction[0] ** 2 + direction[1] ** 2
                           + direction[2] ** 2)
        if length <= 0.0:
            return (0.0, 1.0, 0.0)
        return (direction[0] / length, direction[1] / length,
                direction[2] / length)

    def _unique_id(self, base: str) -> str:
        used = self._interactables
        if base not in used:
            return base
        suffix = 2
        while f"{base}-{suffix}" in used:
            suffix += 1
        return f"{base}-{suffix}"
