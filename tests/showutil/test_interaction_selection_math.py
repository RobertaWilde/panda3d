"""Unit tests for the Panda3D-free interaction selection math core.

These tests run with plain ``python -m unittest`` as well as pytest and
need no graphics context or Panda3D build.  They encode every acceptance
clause of the overlap-selection feedback:

* the selected target is the nearest visible surface on the actual ray
  (the exact sight line / distance consistency);
* a deterministic randomized oracle campaign reports a misselection rate
  of exactly ``0`` across thousands of adversarial scenes, including stacks
  of up to ten overlapping layers;
* the pre-fix legacy scan reproduces the reported "triggers the farther
  object" bug and is kept as the performance baseline.
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.InteractionSelectionMath import (  # noqa: E402
    KIND_INTERACTABLE,
    KIND_OCCLUDER,
    REASON_NO_CANDIDATE,
    REASON_NO_HIT,
    REASON_OCCLUDED,
    REASON_SELECTED,
    InteractionTarget,
    Occluder,
    Ray,
    RayHit,
    SelectionLog,
    decide,
    decide_hits,
    normalize,
    ray_sphere_entry,
    resolve_hits,
    select_interaction_target,
    select_legacy_target,
    select_nearest_id,
)


def target(target_id, center, radius=0.8, **kwargs):
    return InteractionTarget(target_id=target_id, center=tuple(center),
                             radius=radius, **kwargs)


def stack(layer_count=10, first_center=2.0, spacing=0.6, radius=0.8,
          seed=7, shuffle=True, id_prefix="layer"):
    """Ten (or N) overlapping spheres along +Y, optionally shuffled."""
    targets = [
        target(f"{id_prefix}-{index}",
               (0.0, first_center + index * spacing, 0.0), radius)
        for index in range(layer_count)
    ]
    if shuffle:
        random.Random(seed).shuffle(targets)
    return Ray((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), targets


def oracle_select(ray, targets, occluders=(), max_distance=None):
    """Independent ground-truth implementation written for the tests.

    Returns ``(selected_id, reason, blocker_id)`` using a separate,
    straightforward quadratic solver and an explicit front-to-back scan.
    """
    origin = ray.origin
    direction = ray.direction

    def entry(center, radius):
        ox = origin[0] - center[0]
        oy = origin[1] - center[1]
        oz = origin[2] - center[2]
        b = ox * direction[0] + oy * direction[1] + oz * direction[2]
        c = ox * ox + oy * oy + oz * oz - radius * radius
        if c <= 0.0:
            return 0.0
        disc = b * b - c
        if disc < 0.0:
            return None
        root = math.sqrt(disc)
        near = -b - root
        if near >= 0.0:
            return near
        far = -b + root
        return far if far >= 0.0 else None

    visible_targets = [t for t in targets if t.visible and t.enabled]
    if not visible_targets:
        return None, REASON_NO_CANDIDATE, None

    surfaces = []  # (distance, order, kind, id)
    for index, item in enumerate(targets):
        if not item.visible or not item.enabled:
            continue
        distance = entry(item.center, item.radius)
        if distance is None:
            continue
        limit = item.max_distance if item.max_distance is not None else max_distance
        if limit is not None and distance > limit + 1e-9:
            continue
        order = item.order if item.order is not None else index
        surfaces.append((distance, order, KIND_INTERACTABLE, item.target_id))
    for index, item in enumerate(occluders):
        distance = entry(item.center, item.radius)
        if distance is None:
            continue
        surfaces.append((distance, 1_000_000 + index, KIND_OCCLUDER,
                         item.occluder_id))

    if not surfaces:
        return None, REASON_NO_HIT, None
    surfaces.sort(key=lambda row: (row[0], row[1]))
    distance, _order, kind, hit_id = surfaces[0]
    if kind == KIND_INTERACTABLE:
        return hit_id, REASON_SELECTED, None
    return None, REASON_OCCLUDED, hit_id


class TestRayGeometry(unittest.TestCase):
    def test_normalize_and_point_at(self):
        ray = Ray((1.0, 2.0, 3.0), (0.0, 3.0, 4.0))
        self.assertAlmostEqual(sum(v * v for v in ray.direction), 1.0,
                               places=12)
        point = ray.point_at(2.0)
        self.assertAlmostEqual(point[1], 2.0 + 2.0 * 0.6)
        self.assertEqual(normalize((0.0, 0.0, 0.0)), (0.0, 0.0, 0.0))

    def test_ray_sphere_entry_basic(self):
        # Ray from origin along +Y hits sphere center (0,5,0) r=1 at 4.
        self.assertAlmostEqual(
            ray_sphere_entry((0, 0, 0), (0, 1, 0), (0, 5, 0), 1.0), 4.0)
        # Miss: sphere far off the ray axis.
        self.assertIsNone(
            ray_sphere_entry((0, 0, 0), (0, 1, 0), (10, 5, 0), 1.0))
        # Sphere behind the origin.
        self.assertIsNone(
            ray_sphere_entry((0, 0, 0), (0, 1, 0), (0, -5, 0), 1.0))
        # Origin inside the sphere reports an immediate hit at 0.
        self.assertEqual(
            ray_sphere_entry((0, 5, 0), (0, 1, 0), (0, 5, 0), 1.0), 0.0)
        # Tangent hit is accepted within tolerance.
        tangent = ray_sphere_entry((0, 0, 0), (0, 1, 0), (1.0, 5.0, 0), 1.0)
        self.assertIsNotNone(tangent)
        self.assertAlmostEqual(tangent, 5.0, places=6)


class TestCanonicalOverlap(unittest.TestCase):
    def test_two_overlapping_pickups_picks_feet_object(self):
        # Camera/eye at (0,-4,3) looking at the ground spot near origin.
        origin = (0.0, -4.0, 3.0)
        aim = (0.0, 0.0, 0.2)
        direction = tuple(aim[i] - origin[i] for i in range(3))
        ray = Ray(origin, direction)
        feet = target("feet-item", (0.0, 0.0, 0.1), 0.55)
        farther = target("far-item", (0.05, 0.35, 0.55), 0.55)

        # Registration order deliberately puts the near object last.
        result = select_interaction_target(ray, [farther, feet])
        self.assertEqual(result.selected_id, "feet-item")
        self.assertEqual(result.reason, REASON_SELECTED)
        self.assertEqual(select_nearest_id(ray, [farther, feet]),
                         "feet-item")
        self.assertEqual(decide(ray, [farther, feet]).selected_id,
                         "feet-item")

        # The old buggy scan triggers the farther object -- the report.
        self.assertEqual(select_legacy_target(ray, [farther, feet]),
                         "far-item")

        # Recorded distances agree with the geometry ordering.
        ids_by_distance = [(hit.target_id, hit.distance) for hit in result.hits]
        self.assertEqual(ids_by_distance[0][0], "feet-item")
        self.assertLess(ids_by_distance[0][1], ids_by_distance[1][1])

    def test_ten_overlapping_layers_pick_nearest_for_every_order(self):
        for seed in (1, 2, 3, 4, 5):
            ray, targets = stack(seed=seed)
            with self.subTest(seed=seed):
                result = select_interaction_target(ray, targets)
                self.assertEqual(result.selected_id, "layer-0")
                self.assertEqual(result.reason, REASON_SELECTED)
                self.assertAlmostEqual(result.selected_distance, 1.2,
                                       places=9)
                self.assertEqual(select_nearest_id(ray, targets), "layer-0")
                decision = decide(ray, targets)
                self.assertEqual(decision.selected_id, "layer-0")
                self.assertEqual(decision.reason, REASON_SELECTED)
                # All ten layers produced ordered hits.
                self.assertEqual(len(result.hits), 10)
                distances = [hit.distance for hit in result.hits]
                self.assertEqual(distances, sorted(distances))
                # The legacy baseline still witnesses the farthest bug.
                self.assertEqual(select_legacy_target(ray, targets),
                                 "layer-9")

        # Explicit forward and reverse registration orders.
        ray, forward = stack(shuffle=False)
        self.assertEqual(select_nearest_id(ray, forward), "layer-0")
        reverse = list(reversed(forward))
        self.assertEqual(select_nearest_id(ray, reverse), "layer-0")
        # The distance-based legacy rule always lands on the geometrically
        # farthest layer, independent of registration order.
        self.assertEqual(select_legacy_target(ray, reverse), "layer-9")

    def test_ten_layer_stack_with_tight_overlap(self):
        # Spacing much smaller than diameter: a genuine ten-object pile.
        ray, targets = stack(layer_count=10, first_center=1.0,
                             spacing=0.25, radius=0.9, seed=9)
        result = select_interaction_target(ray, targets)
        self.assertEqual(result.selected_id, "layer-0")
        self.assertAlmostEqual(result.selected_distance, 0.1, places=6)
        self.assertEqual(len(result.hits), 10)


class TestSelectionRules(unittest.TestCase):
    def test_occluder_in_front_blocks(self):
        ray, targets = stack(layer_count=3)
        wall = Occluder("wall", (0.0, 1.0, 0.0), 0.4)  # entry at 0.6
        result = select_interaction_target(ray, targets, [wall])
        self.assertEqual(result.reason, REASON_OCCLUDED)
        self.assertIsNone(result.selected_id)
        self.assertEqual(result.blocker_id, "wall")
        self.assertAlmostEqual(result.blocker_distance, 0.6, places=9)
        decision = decide(ray, targets, [wall])
        self.assertEqual(decision.reason, REASON_OCCLUDED)
        self.assertEqual(decision.blocker_id, "wall")
        blocked_result = select_interaction_target(ray, targets, [wall])
        self.assertIsNone(blocked_result.selected_id)

    def test_occluder_behind_target_does_not_block(self):
        ray, targets = stack(layer_count=2)
        wall = Occluder("far-wall", (0.0, 20.0, 0.0), 1.0)
        result = select_interaction_target(ray, targets, [wall])
        self.assertEqual(result.selected_id, "layer-0")

    def test_only_occluder_hit_reports_blocked(self):
        ray = Ray((0, 0, 0), (0, 1, 0))
        wall = Occluder("wall", (0, 5, 0), 1.0)
        result = select_interaction_target(ray, [], [wall])
        self.assertEqual(result.reason, REASON_NO_CANDIDATE)

        # With candidates present but missing the ray and a wall hit.
        miss = target("miss", (10, 5, 0), 1.0)
        result = select_interaction_target(ray, [miss], [wall])
        self.assertEqual(result.reason, REASON_OCCLUDED)
        self.assertEqual(result.blocker_id, "wall")
        self.assertEqual(decide(ray, [miss], [wall]).reason,
                         REASON_OCCLUDED)

    def test_hidden_and_disabled_targets_skipped(self):
        ray = Ray((0, 0, 0), (0, 1, 0))
        near = target("near", (0, 2, 0), 0.8, visible=False)
        mid = target("mid", (0, 3, 0), 0.8, enabled=False)
        far = target("far", (0, 4, 0), 0.8)
        result = select_interaction_target(ray, [near, mid, far])
        self.assertEqual(result.selected_id, "far")
        self.assertEqual(select_nearest_id(ray, [near, mid, far]), "far")

        result = select_interaction_target(ray, [near, mid])
        self.assertEqual(result.reason, REASON_NO_CANDIDATE)

    def test_range_gate(self):
        ray = Ray((0, 0, 0), (0, 1, 0))
        near = target("near", (0, 2, 0), 0.8)   # entry 1.2
        far = target("far", (0, 9, 0), 0.8)     # entry 8.2
        self.assertEqual(
            select_interaction_target(ray, [near, far],
                                      max_distance=5.0).selected_id,
            "near")
        result = select_interaction_target(ray, [far], max_distance=5.0)
        self.assertEqual(result.reason, REASON_NO_HIT)
        self.assertIsNone(select_nearest_id(ray, [far], max_distance=5.0))

        # Per-target range overrides the frame limit.
        far_limited = target("far", (0, 9, 0), 0.8, max_distance=10.0)
        self.assertEqual(
            select_interaction_target(ray, [far_limited],
                                      max_distance=1.0).selected_id,
            "far")

    def test_exact_tie_uses_registration_order(self):
        ray = Ray((0, 0, 0), (0, 1, 0))
        first = target("first", (0, 5, 0), 1.0)
        second = target("second", (0, 5, 0), 1.0)
        result = select_interaction_target(ray, [first, second])
        self.assertEqual(result.selected_id, "first")
        # Reversed registration flips the deterministic winner.
        result = select_interaction_target(ray, [second, first])
        self.assertEqual(result.selected_id, "second")

    def test_resolve_hits_sorts_unsorted_input(self):
        ray = Ray((0, 0, 0), (0, 1, 0))
        hits = [
            RayHit("far", 9.0, (0, 9, 0), KIND_INTERACTABLE, 1),
            RayHit("near", 1.0, (0, 1, 0), KIND_INTERACTABLE, 0),
            RayHit("wall", 0.5, (0, 0.5, 0), KIND_OCCLUDER,
                   1_000_000),
        ]
        result = resolve_hits(ray, hits)
        self.assertEqual(result.reason, REASON_OCCLUDED)
        self.assertEqual(result.blocker_id, "wall")
        self.assertEqual([h.target_id for h in result.hits],
                         ["wall", "near", "far"])

        # Without the wall the nearest interactable wins even if the
        # input list is unordered.
        result = resolve_hits(ray, hits[:2])
        self.assertEqual(result.selected_id, "near")
        decision = decide_hits(hits)
        self.assertEqual(decision.reason, REASON_OCCLUDED)
        self.assertEqual(decision.blocker_id, "wall")

    def test_selection_log_records_and_formats(self):
        ray, targets = stack(layer_count=3)
        log = SelectionLog(capacity=2)
        for frame in range(5):
            select_interaction_target(ray, targets, frame=frame, log=log)
        self.assertEqual(len(log.records), 2)
        self.assertEqual(log.latest.frame, 4)
        table = log.format_table()
        self.assertIn("layer-0", table)
        self.assertIn("frame | selected", table)
        log.clear()
        self.assertIsNone(log.latest)
        summary = select_interaction_target(ray, targets).format_text()
        self.assertIn("layer-0", summary)


class TestRandomizedOracleCampaign(unittest.TestCase):
    """Thousands of seeded random scenes vs an independent oracle."""

    SCENES = 4000

    def _random_scene(self, rng, force_stack=False):
        if force_stack or rng.random() < 0.4:
            count = rng.randint(2, 10)
            first = rng.uniform(0.5, 3.0)
            spacing = rng.uniform(0.15, 0.9)
            radius = rng.uniform(0.5, 1.1)
            targets = [
                target(f"stack-{i}",
                       (rng.uniform(-0.15, 0.15),
                        first + i * spacing,
                        rng.uniform(-0.15, 0.15)),
                       radius,
                       visible=rng.random() > 0.08,
                       enabled=rng.random() > 0.08)
                for i in range(count)
            ]
            origin = (rng.uniform(-0.3, 0.3), rng.uniform(-1.0, 0.0),
                      rng.uniform(-0.3, 0.3))
            direction = (rng.uniform(-0.05, 0.05), 1.0,
                         rng.uniform(-0.05, 0.05))
            ray = Ray(origin, direction)
            occluders = []
        else:
            origin = tuple(rng.uniform(-5, 5) for _ in range(3))
            direction = normalize(tuple(rng.uniform(-1, 1) for _ in range(3)))
            ray = Ray(origin, direction)
            target_count = rng.randint(0, 12)
            targets = []
            for i in range(target_count):
                # Place centers near the ray so many scenes actually hit.
                t = rng.uniform(0.5, 20.0)
                center = (origin[0] + direction[0] * t
                          + rng.uniform(-2.0, 2.0),
                          origin[1] + direction[1] * t
                          + rng.uniform(-2.0, 2.0),
                          origin[2] + direction[2] * t
                          + rng.uniform(-2.0, 2.0))
                targets.append(target(
                    f"item-{i}", center, rng.uniform(0.3, 1.6),
                    visible=rng.random() > 0.1,
                    enabled=rng.random() > 0.1,
                    max_distance=(rng.choice([None, None,
                                              rng.uniform(2, 25)]))))
            occluders = [
                Occluder(f"block-{i}",
                         tuple(origin[j] + direction[j] * rng.uniform(0.5, 15)
                               + rng.uniform(-1.5, 1.5) for j in range(3)),
                         rng.uniform(0.3, 1.4))
                for i in range(rng.randint(0, 4))
            ]
        max_distance = rng.choice([None, None, None, rng.uniform(3, 30)])
        return ray, targets, occluders, max_distance

    def test_misselection_rate_is_zero(self):
        rng = random.Random(73033)
        mismatches = []
        kernel_mismatches = []
        blocked_scenes = 0
        stack_scenes = 0
        for scene_index in range(self.SCENES):
            force_stack = scene_index % 5 == 0
            if force_stack:
                stack_scenes += 1
            ray, targets, occluders, max_distance = self._random_scene(
                rng, force_stack=force_stack)
            expected_id, expected_reason, expected_blocker = oracle_select(
                ray, targets, occluders, max_distance)

            result = select_interaction_target(
                ray, targets, occluders, max_distance=max_distance,
                frame=scene_index)
            if (result.selected_id != expected_id
                    or result.reason != expected_reason
                    or result.blocker_id != expected_blocker):
                mismatches.append((scene_index, expected_id,
                                   expected_reason, expected_blocker,
                                   result.selected_id, result.reason,
                                   result.blocker_id))

            decision = decide(ray, targets, occluders, max_distance)
            if (decision.selected_id != expected_id
                    or decision.reason != expected_reason
                    or decision.blocker_id != expected_blocker):
                kernel_mismatches.append((scene_index, expected_id,
                                           expected_reason,
                                           decision.selected_id,
                                           decision.reason))
            if expected_reason == REASON_OCCLUDED:
                blocked_scenes += 1

        total = self.SCENES
        misselection_rate = len(mismatches) / total
        self.assertEqual(mismatches, [],
                         msg=f"first mismatches: {mismatches[:5]}")
        self.assertEqual(kernel_mismatches, [],
                         msg=f"kernel mismatches: {kernel_mismatches[:5]}")
        self.assertEqual(misselection_rate, 0.0)
        # The campaign must actually exercise the hard cases.
        self.assertGreater(stack_scenes, 100)
        self.assertGreater(blocked_scenes, 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
