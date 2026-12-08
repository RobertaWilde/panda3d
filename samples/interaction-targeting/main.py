#!/usr/bin/env python

"""Overlap-aware interaction targeting demo.

Ten interactable pickups are stacked on the same sight line (heavy
overlap, like several items piled on one spot).  The corrected
:class:`~showutil.InteractionSelector.InteractionSelector` casts the real
sight ray every frame through Panda3D's collision system and always
selects the nearest visible layer, so the interaction key picks the item
the player is actually looking at / standing over.

The demo also runs a compact legacy judge that keeps the *farthest* ray
hit, reproducing the reported bug (the key triggers the distant object
and the player has to move).  Press ``L`` to switch between the new and
legacy judgments and compare the highlighted target.

Controls (interactive window):

* mouse move        - aim the sight ray (screen center when the mouse is
                      not over the window)
* ``Space`` / ``E`` - interact with the current target
* ``L``             - toggle corrected nearest vs legacy farthest judge
* ``R``             - restore all pickups
* ``Esc``           - quit

Headless self-check (used by CI / scripted verification):

    python samples/interaction-targeting/main.py --headless

It stacks ten overlapping pickups, verifies the corrected selector picks
layers ``0..9`` in nearest order as each is collected, checks a swept
sight line for zero misselections, confirms the legacy judge returns the
farthest layer, and exits non-zero on any failure.
"""

import math
import os
import sys

from direct.showbase.ShowBase import ShowBase
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import (
    AmbientLight,
    BitMask32,
    CardMaker,
    CollisionHandlerQueue,
    CollisionNode,
    CollisionRay,
    CollisionSphere,
    CollisionTraverser,
    DirectionalLight,
    TextNode,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "direct", "src"))

from showutil.InteractionSelector import InteractionSelector  # noqa: E402

COLLIDE_MASK = BitMask32.bit(0)
LAYER_COUNT = 10
FIRST_Y = 1.5
SPACING = 0.55
PROXY_RADIUS = 0.7


class LegacyPickJudge:
    """The pre-fix engine judgment: same ray, farthest hit wins.

    This is a small faithful model of the reported behavior used only for
    the side-by-side demonstration and the headless regression witness.
    """

    def __init__(self, root):
        self.root = root
        self.traverser = CollisionTraverser("legacy-interaction")
        self.queue = CollisionHandlerQueue()
        self.ray = CollisionRay()
        node = CollisionNode("legacy-pick-ray")
        node.setIntoCollideMask(BitMask32.allOff())
        node.addSolid(self.ray)
        self.picker = root.attachNewNode(node)
        self.traverser.addCollider(self.picker, self.queue)

    def set_world_ray(self, origin, direction):
        self.picker.reparentTo(self.root)
        self.picker.setPos(0, 0, 0)
        self.ray.setOrigin(*origin)
        length = math.sqrt(sum(component * component for component in direction))
        self.ray.setDirection(*(component / length for component in direction))

    def set_screen_ray(self, camera_node_path, mouse_x, mouse_y):
        self.picker.reparentTo(camera_node_path)
        self.picker.setPos(0, 0, 0)
        self.picker.setHpr(0, 0, 0)
        self.ray.setFromLens(camera_node_path.node(), mouse_x, mouse_y)

    def judge(self):
        """Return ``(target_id, distance)`` of the farthest ray hit."""
        self.queue.clearEntries()
        self.traverser.traverse(self.root)
        chosen_id = None
        farthest = -1.0
        for index in range(self.queue.getNumEntries()):
            entry = self.queue.getEntry(index)
            surface = entry.getSurfacePoint(self.picker)
            origin = self.ray.getOrigin()
            distance = float((surface - origin).length())
            target_id = entry.getIntoNodePath().getName()
            if distance >= farthest:
                farthest = distance
                chosen_id = target_id
        return chosen_id, farthest


def make_visible_box(loader, parent, color, scale=0.5):
    """Load the repository box model when available, else a colored card."""
    model_path = os.path.join(REPO_ROOT, "models", "box.egg")
    visual = None
    if os.path.exists(model_path):
        try:
            visual = loader.loadModel(model_path)
        except Exception:
            visual = None
    if visual is None:
        card = CardMaker("pickup-card")
        card.setFrame(-1, 1, -1, 1)
        visual = parent.attachNewNode(card.generate())
        visual.lookAt(0, -1, 0)
    visual.reparentTo(parent)
    visual.setScale(scale)
    visual.setColor(color[0], color[1], color[2], 1.0)
    return visual


class InteractionTargetingDemo(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)
        self.disableMouse()
        self.setBackgroundColor(0.05, 0.06, 0.09, 1.0)

        self.mode = "new"
        self.picked = []
        self.pickups = {}
        self.highlighted = None
        self.status_text = "Ready"

        self._build_lights()
        self._build_stack()

        self.selector = InteractionSelector(
            root=self.render, messenger=self.messenger,
            collide_mask=COLLIDE_MASK, history_capacity=60)
        self.legacy = LegacyPickJudge(self.render)
        self._register_pickups()

        self._build_hud()
        self._bind_input()
        self.taskMgr.add(self._update, "interaction-targeting-update")

    def _register_pickups(self):
        for layer_id, entry in self.pickups.items():
            def make_action(layer_id=layer_id):
                return lambda: self._collect(layer_id)
            self.selector.register(
                entry["root"], target_id=layer_id,
                action=make_action(), data={"index": entry["index"]})

    # ------------------------------------------------------------- scene

    def _build_lights(self):
        ambient = AmbientLight("ambient")
        ambient.setColor((0.55, 0.55, 0.65, 1.0))
        ambient_np = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_np)

        sun = DirectionalLight("sun")
        sun.setColor((1.0, 0.95, 0.85, 1.0))
        sun_np = self.render.attachNewNode(sun)
        sun_np.setHpr(35.0, -50.0, 0.0)
        self.render.setLight(sun_np)

    def _build_stack(self):
        # A faint ground reference plane made from a large card.
        ground_maker = CardMaker("ground")
        ground_maker.setFrame(-12, 12, -12, 12)
        ground = self.render.attachNewNode(ground_maker.generate())
        ground.setPos(0, 3.0, -1.2)
        ground.setP(-90)
        ground.setColor(0.12, 0.14, 0.18, 1.0)

        for index in range(LAYER_COUNT):
            layer_id = f"pickup-{index:02d}"
            depth = FIRST_Y + index * SPACING
            root = self.render.attachNewNode(f"pickup-root-{layer_id}")
            root.setPos(0.0, depth, 0.0)

            hue = index / max(1, LAYER_COUNT - 1)
            color = (0.25 + 0.75 * hue,
                     0.9 - 0.55 * hue,
                     0.95 - 0.6 * hue)
            visual = make_visible_box(self.loader, root, color)
            visual.setTag("layer-index", str(index))

            collision_node = CollisionNode(f"{layer_id}")
            collision_node.addSolid(CollisionSphere(0.0, 0.0, 0.0,
                                                    PROXY_RADIUS))
            collision_node.setIntoCollideMask(COLLIDE_MASK)
            collision = root.attachNewNode(collision_node)

            self.pickups[layer_id] = {
                "root": root, "visual": visual, "color": color,
                "index": index, "collision": collision,
            }

    def _build_hud(self):
        self.title = OnscreenText(
            text="Panda3D - Overlap Interaction Targeting",
            parent=self.a2dTopLeft, pos=(0.06, -0.05), scale=0.055,
            fg=(1, 1, 1, 1), align=TextNode.ALeft)
        self.help = OnscreenText(
            text="Mouse: aim | Space/E: interact | L: toggle new/legacy "
                 "judge | R: reset | Esc: quit",
            parent=self.a2dTopLeft, pos=(0.06, -0.11), scale=0.035,
            fg=(0.8, 0.85, 0.95, 1), align=TextNode.ALeft)
        self.hud = OnscreenText(
            text="", parent=self.a2dBottomLeft, pos=(0.06, 0.08),
            scale=0.045, fg=(1, 0.95, 0.5, 1), align=TextNode.ALeft,
            mayChange=True)
        self.message = OnscreenText(
            text="", parent=self.a2dBottomCenter, pos=(0.0, 0.12),
            scale=0.06, fg=(0.6, 1.0, 0.7, 1), align=TextNode.ACenter,
            mayChange=True)

    def _bind_input(self):
        self.accept("space", self.on_interact)
        self.accept("e", self.on_interact)
        self.accept("l", self.toggle_mode)
        self.accept("r", self.reset_scene)
        self.accept("escape", sys.exit)

    # ------------------------------------------------------------- logic

    def _aim_point(self):
        if self.mouseWatcherNode.hasMouse():
            mouse = self.mouseWatcherNode.getMouse()
            return mouse.getX(), mouse.getY()
        return 0.0, 0.0

    def _update(self, task):
        mouse_x, mouse_y = self._aim_point()
        if self.mode == "new":
            # ShowBase keeps the movable camera rig in ``base.camera``
            # (a ModelNode); ``base.cam`` is the NodePath wrapping the
            # actual Camera/LensNode the ray is built from.
            self.selector.set_screen_ray(self.cam, mouse_x, mouse_y)
            result = self.selector.update()
            self.current_id = result.selected_id
            self.current_distance = result.selected_distance
            self.current_reason = result.reason
        else:
            self.legacy.set_screen_ray(self.cam, mouse_x, mouse_y)
            self.current_id, self.current_distance = self.legacy.judge()
            self.current_reason = "legacy-farthest"

        self._update_highlight()
        distance_text = (f"{self.current_distance:.2f} m"
                         if isinstance(self.current_distance, (int, float))
                         else "-")
        self.hud.setText(
            f"mode: {self.mode.upper()}   target: {self.current_id or 'none'}"
            f"   sight distance: {distance_text}   ({self.current_reason})"
            f"   collected: {len(self.picked)}/{LAYER_COUNT}")
        return task.cont

    def _update_highlight(self):
        if self.highlighted is not None:
            previous = self.pickups.get(self.highlighted)
            if previous is not None and not previous["root"].isHidden():
                color = previous["color"]
                previous["visual"].setColor(color[0], color[1], color[2],
                                            1.0)
                previous["visual"].setScale(0.5)
        self.highlighted = self.current_id if self.current_id in self.pickups else None
        if self.highlighted is not None:
            entry = self.pickups[self.highlighted]
            if not entry["root"].isHidden():
                entry["visual"].setColor(1.0, 1.0, 0.4, 1.0)
                entry["visual"].setScale(0.62)

    def on_interact(self):
        target_id = getattr(self, "current_id", None)
        if not target_id or target_id not in self.pickups:
            self.message.setText("No interactable on the sight line")
            return
        if self.mode == "new":
            self.selector.activate(target_id)
        self._collect(target_id)

    def _collect(self, layer_id):
        entry = self.pickups[layer_id]
        if entry["root"].isHidden():
            return
        entry["root"].hide()
        self.picked.append(layer_id)
        self.message.setText(f"Collected {layer_id} "
                             f"(nearest visible target)")

    def toggle_mode(self):
        self.mode = "legacy" if self.mode == "new" else "new"
        self.message.setText(f"Judgment mode: {self.mode}")

    def reset_scene(self):
        for layer_id, entry in self.pickups.items():
            entry["root"].show()
            entry["visual"].setColor(entry["color"][0], entry["color"][1],
                                     entry["color"][2], 1.0)
            entry["visual"].setScale(0.5)
        self.picked.clear()
        self.highlighted = None
        self.message.setText("All pickups restored")

    # ------------------------------------------------------- headless check

    def headless_self_check(self):
        """Scripted acceptance run; returns process exit code."""
        failures = []
        world_origin = (0.0, -10.0, 0.0)
        world_direction = (0.0, 1.0, 0.0)
        self.selector.set_world_ray(world_origin, world_direction)
        self.legacy.set_world_ray(world_origin, world_direction)

        # 1) The legacy judge reproduces the farthest-object bug.
        legacy_id, legacy_distance = self.legacy.judge()
        print(f"[headless] legacy farthest judge -> {legacy_id} "
              f"({legacy_distance:.2f})")
        if legacy_id != "pickup-09":
            failures.append(f"legacy judge returned {legacy_id!r}, "
                            "expected pickup-09")

        # 2) Swept sight lines must always select the nearest layer.
        sweep_errors = 0
        for frame in range(360):
            angle = 2.0 * math.pi * frame / 360.0
            direction = (0.008 * math.sin(angle), 1.0,
                         0.008 * math.cos(angle))
            self.selector.set_world_ray(world_origin, direction)
            result = self.selector.update(frame=frame)
            if result.selected_id != "pickup-00":
                sweep_errors += 1
        print(f"[headless] swept-ray misselections: {sweep_errors}/360")
        if sweep_errors:
            failures.append(f"{sweep_errors} swept rays selected the "
                            "wrong layer")

        # Restore the central ray and collect the stack in nearest order.
        self.selector.set_world_ray(world_origin, world_direction)
        collected_order = []
        for expected_index in range(LAYER_COUNT):
            result = self.selector.update(frame=1000 + expected_index)
            expected_id = f"pickup-{expected_index:02d}"
            if result.selected_id != expected_id:
                failures.append(
                    f"collect step {expected_index}: selector chose "
                    f"{result.selected_id!r}, expected {expected_id}")
                break
            if not self.selector.activate(result.selected_id):
                failures.append(f"activate({expected_id}) failed")
                break
            self._collect(result.selected_id)
            collected_order.append(result.selected_id)
        print(f"[headless] collection order: {collected_order}")
        if collected_order != [f"pickup-{i:02d}"
                               for i in range(LAYER_COUNT)]:
            failures.append("collection order was not nearest-first")

        # 3) Timing sanity for one thousand selector frames (report only).
        self.reset_scene()
        self.selector.set_world_ray(world_origin, world_direction)
        import time
        start = time.perf_counter()
        for frame in range(1000):
            self.selector.update(frame=frame)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        print(f"[headless] 1000 selector frames: {elapsed_ms:.2f} ms "
              f"({elapsed_ms:.1f} us/frame)")

        if failures:
            print("[headless] FAIL:")
            for failure in failures:
                print(f"  - {failure}")
            return 1
        print("[headless] PASS: nearest-visible selection, zero "
              "misselections across 360 swept rays, nearest-first pickup")
        return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    headless = "--headless" in argv
    if headless:
        from panda3d.core import loadPrcFileData
        loadPrcFileData("", "window-type none")

    demo = InteractionTargetingDemo()
    if headless:
        try:
            return_code = demo.headless_self_check()
        finally:
            demo.destroy()
        return return_code
    demo.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
