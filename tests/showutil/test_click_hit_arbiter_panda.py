#!/usr/bin/env python3
"""Optional Panda3D integration tests for ClickHitArbiter.

The core behavior is covered by test_click_hit_arbiter.py without Panda.
This file exercises the adapter against the real MouseWatcher C++ objects
when Panda3D is importable.
"""

import sys
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "direct" / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

try:
    from panda3d.core import MouseWatcher, MouseWatcherRegion
except ImportError:  # pragma: no cover - environment without Panda3D
    MouseWatcher = None
    MouseWatcherRegion = None

from showutil.ClickHitArbiter import (  # noqa: E402
    ClickHitArbitrationError,
    PandaClickGate,
    surfaces_from_mouse_watcher,
)


@unittest.skipIf(MouseWatcher is None, "Panda3D is not installed")
class PandaMouseWatcherIntegrationTests(unittest.TestCase):
    def test_real_regions_use_panda_sort_and_frame(self):
        watcher = MouseWatcher("click-hit-arbiter-test")
        background = MouseWatcherRegion("PGMouseWatcherBackground", 0.0, 0.0, 0.0, 0.0)
        background.set_active(False)
        lower = MouseWatcherRegion("lower-panel", -1.0, 1.0, -1.0, 1.0)
        lower.set_sort(100)
        button = MouseWatcherRegion("camera-button", -0.2, 0.2, -0.2, 0.2)
        button.set_sort(32778)

        for region in (background, lower, button):
            watcher.add_region(region)

        surfaces = surfaces_from_mouse_watcher(watcher)
        by_id = {surface.id: surface for surface in surfaces}
        self.assertNotIn("PGMouseWatcherBackground", by_id)
        self.assertEqual(by_id["lower-panel"].order, 100)
        self.assertEqual(by_id["camera-button"].order, 32778)
        self.assertAlmostEqual(by_id["camera-button"].frame[0], -0.2, places=5)

        gate = PandaClickGate(watcher)
        result = gate.consume(0.0, 0.0)
        self.assertTrue(result.decision.accepted)
        self.assertEqual(result.decision.hit_id, "camera-button")
        self.assertEqual(result.decision.order, 32778)

        calls = []
        dispatched = gate.dispatch(
            surfaces,
            0.0,
            0.0,
            on_hit=lambda decision, target: calls.append(decision.hit_id),
        )
        self.assertTrue(dispatched.delivered)
        self.assertEqual(calls, ["camera-button"])

    def test_real_watcher_without_mouse_position_is_reported(self):
        gate = PandaClickGate(MouseWatcher("fresh-watcher"))
        with self.assertRaises(ClickHitArbitrationError):
            gate.current_pointer()

    def test_real_watcher_miss_returns_no_hit(self):
        watcher = MouseWatcher("miss-test")
        watcher.add_region(MouseWatcherRegion("small-button", -0.2, 0.2, -0.2, 0.2))
        gate = PandaClickGate(watcher)
        result = gate.consume(0.9, 0.9)
        self.assertFalse(result.decision.accepted)
        self.assertEqual(result.decision.reason, "no-hit")


if __name__ == "__main__":
    unittest.main(verbosity=2)
