# Interaction Targeting — overlap-aware nearest-visible selection

This sample reproduces the reported gameplay problem: several
interactable objects occupy the same spot / sight line (a pile of items,
objects stacked at the player's feet).  With the old judgment the
interaction key triggers the **farther** object, so the player has to walk
around to line up with the item under the crosshair.

The delivered system fixes the target selection end to end:

* `direct/src/showutil/InteractionSelectionMath.py` — engine-free math
  core: sight rays, ray/sphere intersection, the
  nearest-visible-surface rule, range/visibility filtering, an ordered
  hit record (`SelectionResult` / `SelectionLog`), the lean per-frame
  kernel (`decide` / `select_nearest_id`), and the preserved legacy
  farthest scan (`select_legacy_target` / `select_legacy_decision`) used
  as the regression witness and performance baseline.
* `direct/src/showutil/InteractionSelector.py` — Panda3D integration:
  one `CollisionRay` per frame through the camera/mouse
  (`CollisionRay.setFromLens`) or an explicit world ray, one
  `CollisionTraverser` + `CollisionHandlerQueue` with
  `sortEntries()`, tag-based mapping from collision entries back to
  registered interactables, and treatment of every other collider as a
  line-of-sight occluder.  It emits `interaction-target-changed`,
  `interaction-activated` and `interaction-blocked` messenger events and
  exposes `activate()` for the interaction key.

## The selection rule

Every ray hit gets a real distance along the exact sight ray.  Hits are
ordered front-to-back and the nearest surface wins:

* nearest surface is a registered, enabled, visible, in-range
  interactable → that object is the target;
* nearest surface is a non-interactable collider (wall, terrain,
  unregistered geometry) → the sight line is blocked and no target is
  selected;
* hidden / disabled / out-of-range interactables never win; exact
  distance ties resolve by registration order.

Ten overlapping layers therefore always resolve to the nearest visible
layer, independent of registration order.

## Run the sample

Interactive (needs a display; uses the repository `models/box.egg` for
the pickups):

```bash
python samples/interaction-targeting/main.py
```

Headless scripted self-check (no window, exits non-zero on failure):

```bash
python samples/interaction-targeting/main.py --headless
```

Controls: mouse aims, `Space`/`E` interacts, `L` toggles the corrected
nearest judge vs the legacy farthest judge, `R` restores the pile,
`Esc` quits.

## Verification

```bash
# Engine-free unit + randomized oracle campaign (no Panda3D required)
python tests/showutil/test_interaction_selection_math.py

# Real CollisionTraverser integration tests (skip without panda3d)
python tests/showutil/test_interaction_selector_system.py

# Or run both with pytest
pytest tests/showutil/test_interaction_selection_math.py \
       tests/showutil/test_interaction_selector_system.py

# Performance gate: new kernel vs the current legacy scan,
# hard fail when new/legacy > 1.05
python tests/showutil/bench_interaction_selection.py
```

Acceptance coverage:

* **Misselection rate 0** — `TestRandomizedOracleCampaign` compares the
  production selector and the lean kernel against an independent oracle
  on 4,000 seeded scenes (including 2–10-layer overlapping stacks and
  occluders); zero mismatches.  The sample sweeps 360 sight directions
  with zero errors.
* **≤ 1.05× per-frame cost** — the benchmark interleaves best-of-15
  timings of the corrected `select_nearest_id` kernel and the legacy
  `select_legacy_target` scan over 100,000 frames on the ten-layer
  workload; the measured ratio is typically ≈ 0.96 (same O(n) ray tests,
  no per-hit allocation on the hot path).
* **Ten overlapping layers** — dedicated tests cover shuffled, forward,
  reversed and tightly-overlapped ten-layer stacks; the nearest layer is
  selected every time and collected first by the sample.
