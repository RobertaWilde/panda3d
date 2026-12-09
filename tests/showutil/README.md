# Click Hit Arbitration Acceptance Checks

`test_click_hit_arbiter.py` is a standard-library `unittest` suite for
`direct.showutil.ClickHitArbiter`. It does not require a built Panda3D
installation because the arbitration core only uses Python and the optional
Panda adapter uses duck-typed `MouseWatcher` doubles.

Run the full local acceptance gate:

```bash
./tests/showutil/run_click_hit_acceptance.sh
```

Run only the behavioral tests:

```bash
python3 tests/showutil/test_click_hit_arbiter.py -v
```

When Panda3D is available, also run the real `MouseWatcher` adapter tests:

```bash
python3 tests/showutil/test_click_hit_arbiter_panda.py -v
python3 -m pytest tests/showutil -q
```

Run the performance gate:

```bash
python3 tests/showutil/bench_click_hit_arbiter.py
```

The checks map to the delivery contract:

- Single-layer layout selects the registered button while leaving outside
  clicks available to scene picking.
- Ten stacked layers select `layer-9` at overlapping points regardless of
  candidate list order.
- Semi-transparent buttons with alpha values from `0.1` through `0.9` win
  by visual order; opacity never implies click-through.
- Out-of-range coordinates, `NaN`, infinities, non-numeric coordinates,
  invalid frames, invalid viewports, and huge integer orders/depths return
  explicit rejection decisions instead of raising.
- A target destroyed before dispatch is rejected as `target-destroyed`;
  destruction inside a callback is contained and invokes the winner once.
- Duplicate click ids are suppressed by a bounded LRU ring.
- Auxiliary rings are capped at construction size; the arbiter does not retain
  a per-UI hierarchy index.
- Ten thousand sequential clicks with top-layer toggling and eight worker
  threads plus concurrent toggling produce exactly ten thousand delivered
  callbacks with no errors.
- The Panda adapter converts `MouseWatcher` regions, including regions in
  subgroups, and a scene guard calls the photo/scene callback only when no
  live UI region wins.
- The benchmark compares the streaming one-pass arbiter with the existing
  collect-then-sort selection pattern and fails if the best measured ratio
  exceeds `1.05`.
