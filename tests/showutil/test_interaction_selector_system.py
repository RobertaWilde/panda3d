"""Integration tests for the Panda3D InteractionSelector.

These drive the real ``CollisionTraverser`` / ``CollisionRay`` /
``CollisionHandlerQueue`` stack (no graphics window or ShowBase needed)
and verify the end-to-end overlap selection: ten shuffled layers resolve
to the nearest, occlusion blocks the sight line, hide/disable filters
apply, screen-center rays work, and activation/events fire for the
selected target only.

The module skips itself when ``panda3d`` cannot be imported, so the file
also runs in source-only checkouts with plain ``python -m unittest``.
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

try:
    from panda3d.core import (  # noqa: E402
        BitMask32,
        Camera,
    ModelNode,
        CollisionNode,
        CollisionSphere,
        NodePath,
        Point3,
    )
    from showutil.InteractionSelector import (  # noqa: E402
        EVENT_ACTIVATED,
        EVENT_BLOCKED,
        EVENT_TARGET_CHANGED,
        InteractionSelector,
    )
    HAS_PANDA3D = True
except Exception:  # pragma: no cover - exercised in source-only envs
    HAS_PANDA3D = False


class FakeMessenger:
    """Minimal messenger stand-in recording sends and key accepts."""

    def __init__(self):
        self.events = []
        self.accepts = {}

    def send(self, event, *args):
        self.events.append((event, args))

    def accept(self, key, callback):
        self.accepts[key] = callback

    def events_named(self, name):
        return [args for event, args in self.events if event == name]


@unittest.skipUnless(HAS_PANDA3D, "panda3d is required for these tests")
class TestInteractionSelectorEngine(unittest.TestCase):
    MASK = None

    def setUp(self):
        self.MASK = BitMask32.bit(0)
        self.root = NodePath("interaction-test-root")
        self.messenger = FakeMessenger()
        self.calls = []
        self.selector = InteractionSelector(
            root=self.root, messenger=self.messenger,
            collide_mask=self.MASK, history_capacity=32)

    def tearDown(self):
        self.selector.destroy()
        self.root.removeNode()

    def add_layer(self, index, center_y=None, radius=0.8, name=None):
        if center_y is None:
            center_y = 2.0 + index * 0.6
        collision = CollisionNode(name or f"layer-cn-{index}")
        collision.addSolid(CollisionSphere(Point3(0, 0, 0), radius))
        collision.setIntoCollideMask(self.MASK)
        path = self.root.attachNewNode(collision)
        path.setPos(0.0, center_y, 0.0)
        return path

    def register_layers(self, count=10, seed=3, shuffle=True):
        paths = [self.add_layer(i) for i in range(count)]
        order = list(range(count))
        if shuffle:
            random.Random(seed).shuffle(order)
        for registration_index, layer_index in enumerate(order):
            layer_id = f"layer-{layer_index}"
            self.selector.register(
                paths[layer_index], target_id=layer_id,
                action=self._make_action(layer_index),
                data={"layer": layer_index})
        return paths

    def _make_action(self, layer_index):
        def action():
            self.calls.append(layer_index)
        return action

    def test_ten_shuffled_layers_select_nearest_and_activate(self):
        self.register_layers()
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))
        result = self.selector.update(frame=1)

        self.assertEqual(result.selected_id, "layer-0")
        self.assertEqual(result.reason, "selected")
        self.assertAlmostEqual(result.selected_distance, 1.2, places=5)
        self.assertEqual(len(result.hits), 10)
        distances = [hit.distance for hit in result.hits]
        self.assertEqual(distances, sorted(distances))
        # Engine distances match the analytic stack.
        for index, hit in enumerate(result.hits):
            self.assertEqual(hit.target_id, f"layer-{index}")
            self.assertAlmostEqual(hit.distance, 1.2 + index * 0.6,
                                   places=5)

        self.assertTrue(self.selector.activate())
        self.assertEqual(self.calls, [0])
        self.assertTrue(self.selector.activate("layer-3"))
        self.assertEqual(self.calls, [0, 3])
        activated = self.messenger.events_named(EVENT_ACTIVATED)
        self.assertEqual([args[0] for args in activated],
                         ["layer-0", "layer-3"])

    def test_reported_two_overlapping_pickups_at_feet(self):
        # Sight ray from the camera/eye toward the ground spot.
        origin = (0.0, -4.0, 3.0)
        direction = (0.0, 4.0, -2.8)
        near_path = self.add_layer(0, center_y=0.0, radius=0.55,
                                   name="feet-cn")
        near_path.setPos(0.0, 0.0, 0.1)
        far_path = self.add_layer(1, center_y=0.0, radius=0.55,
                                  name="far-cn")
        far_path.setPos(0.05, 0.35, 0.55)
        self.selector.register(far_path, target_id="far-item",
                               action=self._make_action(99))
        self.selector.register(near_path, target_id="feet-item",
                               action=self._make_action(7))
        self.selector.set_world_ray(origin, direction)

        result = self.selector.update()
        self.assertEqual(result.selected_id, "feet-item")
        self.assertTrue(self.selector.activate())
        self.assertEqual(self.calls, [7])

    def test_occluder_blocks_and_transitions_emit_events(self):
        self.register_layers(count=4)
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))
        first = self.selector.update()
        self.assertEqual(first.selected_id, "layer-0")
        changed = self.messenger.events_named(EVENT_TARGET_CHANGED)
        self.assertEqual(changed[0][0], "layer-0")

        wall_path = self.add_layer(99, center_y=1.0, radius=0.4,
                                   name="wall-cn")
        self.selector.register_occluder(wall_path, "wall")
        blocked = self.selector.update()
        self.assertEqual(blocked.reason, "occluded")
        self.assertIsNone(blocked.selected_id)
        self.assertEqual(blocked.blocker_id, "wall")
        self.assertFalse(self.selector.activate())

        blocked_events = self.messenger.events_named(EVENT_BLOCKED)
        self.assertEqual([args[0] for args in blocked_events], ["wall"])
        changed = self.messenger.events_named(EVENT_TARGET_CHANGED)
        self.assertEqual(changed[-1][0], None)

        wall_path.removeNode()
        recovered = self.selector.update()
        self.assertEqual(recovered.selected_id, "layer-0")
        changed = self.messenger.events_named(EVENT_TARGET_CHANGED)
        self.assertEqual(changed[-1][0], "layer-0")

    def test_unregistered_collider_is_an_occluder(self):
        self.register_layers(count=3)
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))
        # Raw collision geometry with no interaction tag.
        blocker = self.add_layer(50, center_y=1.0, radius=0.5,
                                 name="random-scenery")
        result = self.selector.update()
        self.assertEqual(result.reason, "occluded")
        self.assertEqual(result.blocker_id, "random-scenery")
        blocker.removeNode()
        self.assertEqual(self.selector.update().selected_id, "layer-0")

    def test_disabled_and_hidden_regular_root_are_filtered(self):
        self.register_layers(count=3)
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))

        nearest = self.selector.get_interactable("layer-0")
        nearest.set_enabled(False)
        result = self.selector.update()
        self.assertEqual(result.selected_id, "layer-1")
        nearest.set_enabled(True)
        self.assertEqual(self.selector.update().selected_id, "layer-0")

        # A regular object root carrying a collision child: hiding the
        # root (the way a game hides a picked-up item) removes it.
        root_object = self.root.attachNewNode("pickup-root")
        collision = CollisionNode("visual-cn")
        collision.addSolid(CollisionSphere(Point3(0, 0, 0), 0.5))
        collision.setIntoCollideMask(self.MASK)
        child = root_object.attachNewNode(collision)
        child.setPos(0.0, 0.8, 0.0)
        self.selector.register(root_object, target_id="visual-item",
                               action=self._make_action(42))
        result = self.selector.update()
        self.assertEqual(result.selected_id, "visual-item")
        root_object.hide()
        result = self.selector.update()
        self.assertEqual(result.selected_id, "layer-0")
        root_object.show()
        self.assertEqual(self.selector.update().selected_id, "visual-item")

    def test_multiple_collision_nodes_map_to_one_target(self):
        root_object = self.root.attachNewNode("multi-root")
        for index, y in enumerate((2.0, 3.0, 4.0)):
            collision = CollisionNode(f"multi-cn-{index}")
            collision.addSolid(CollisionSphere(Point3(0, 0, 0), 0.5))
            collision.setIntoCollideMask(self.MASK)
            child = root_object.attachNewNode(collision)
            child.setPos(0.0, y, 0.0)
        self.selector.register(root_object, target_id="multi-item")
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))
        result = self.selector.update()
        self.assertEqual(result.selected_id, "multi-item")
        self.assertEqual(len(result.target_hits), 3)
        self.assertAlmostEqual(result.selected_distance, 1.5, places=5)

    def test_screen_center_ray_uses_camera_lens(self):
        self.register_layers(count=5)
        camera_node = Camera("test-camera")
        camera = self.root.attachNewNode(camera_node)
        camera.setPos(0.0, -10.0, 0.0)
        camera.lookAt(0.0, 5.0, 0.0)
        self.selector.set_screen_ray(camera, 0.0, 0.0)
        result = self.selector.update()
        self.assertEqual(result.selected_id, "layer-0")

    def test_screen_ray_accepts_showbase_style_rig(self):
        # Mimic ShowBase: base.camera is a ModelNode rig and base.cam is
        # the Camera NodePath child carrying the lens.
        self.register_layers(count=5)
        rig = self.root.attachNewNode(ModelNode("camera-rig"))
        rig.setPos(0.0, -10.0, 0.0)
        rig.lookAt(0.0, 5.0, 0.0)
        cam = rig.attachNewNode(Camera("cam"))
        self.selector.set_screen_ray(rig, 0.0, 0.0)
        result = self.selector.update()
        self.assertEqual(result.selected_id, "layer-0")
        # Passing the Camera NodePath directly works as well.
        self.selector.set_screen_ray(cam, 0.0, 0.0)
        self.assertEqual(self.selector.update().selected_id, "layer-0")

    def test_change_listener_and_key_binding(self):
        self.register_layers(count=3)
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))
        changes = []
        self.selector.add_change_listener(
            lambda selected, result: changes.append(selected))
        self.selector.update()
        self.selector.get_interactable("layer-0").set_enabled(False)
        self.selector.update()
        self.assertIn("layer-0", changes)
        self.assertEqual(changes[-1], "layer-1")

        self.selector.bind_key(self.messenger, "space")
        self.assertIn("space", self.messenger.accepts)
        self.messenger.accepts["space"]()
        self.assertEqual(self.calls, [1])

    def test_destroy_detaches_collider(self):
        self.register_layers(count=2)
        self.selector.set_world_ray((0, 0, 0), (0, 1, 0))
        self.selector.update()
        self.assertEqual(self.selector._traverser.getNumColliders(), 1)
        self.selector.destroy()
        self.assertEqual(self.selector._traverser.getNumColliders(), 0)
        self.assertEqual(self.selector._interactables, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
