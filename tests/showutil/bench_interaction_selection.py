#!/usr/bin/env python3
"""Performance gate for overlap-aware interaction target selection.

The feedback report fixes a hard performance requirement: the corrected
per-frame target judgment may cost at most ``1.05x`` of the current
(pre-fix) judgment.  This benchmark measures exactly that comparison on
the headline workload -- ten interactable layers stacked on one sight
line -- using the engine-free math kernel:

* :func:`select_legacy_target` is the "now" implementation: one linear
  scan over registered interactables that keeps the *farthest* ray hit
  (the bug that makes the interaction key trigger the distant object);
* :func:`select_nearest_id` is the corrected lean query: the same single
  ray/sphere test per candidate with the same ``Optional[id]`` result
  shape, tracking the nearest hit instead.

Because the two functions have identical per-candidate work and output
shape, the measured ratio isolates the selection-rule change.  Timings
use interleaved best-of-``RUNS`` totals over ``FRAMES`` decisions so
scheduler noise and load drift cancel between the variants.  The gate
compares the best total time of each variant and fails (non-zero exit
code) when ``new / legacy > max_ratio`` or when the corrected kernel
ever picks the wrong layer.

The richer :func:`select_interaction_target` report (ordered hit table
and :class:`SelectionLog` records) and the :func:`decide` decision object
are timed/reported separately as the opt-in audit path; the budgeted
metric is the per-frame judgment kernel, matching the
detection-vs-pipeline split used by the camera collision benchmark.

Usage::

    python tests/showutil/bench_interaction_selection.py [frames] [max_ratio] [runs]

The script only depends on the standard library and
``showutil.InteractionSelectionMath``, so it runs without a Panda3D build.
"""

import math
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.InteractionSelectionMath import (  # noqa: E402
    InteractionTarget,
    Ray,
    SelectionLog,
    decide,
    select_interaction_target,
    select_legacy_target,
    select_nearest_id,
)

DEFAULT_FRAMES = 50_000
DEFAULT_MAX_RATIO = 1.05
DEFAULT_RUNS = 11
WARMUP = 5_000

#: Depth spacing / radius chosen so the ten proxies genuinely overlap
#: (spacing 0.6 < 2 * radius 1.6) while every layer has a distinct entry
#: distance along the shared sight ray.
LAYER_COUNT = 10
LAYER_FIRST_CENTER = 2.0
LAYER_SPACING = 0.6
LAYER_RADIUS = 0.8


def build_layer_scene(count=LAYER_COUNT, seed=7, shuffle=True):
    """Build ``count`` overlapping spheres stacked along the +Y ray.

    Registration order is shuffled by default so the result cannot depend
    on list order; the geometrically nearest layer is always ``layer-0``
    (smallest center depth).
    """
    targets = [
        InteractionTarget(
            target_id=f"layer-{index}",
            center=(0.0, LAYER_FIRST_CENTER + index * LAYER_SPACING, 0.0),
            radius=LAYER_RADIUS)
        for index in range(count)
    ]
    if shuffle:
        random.Random(seed).shuffle(targets)
    return Ray((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), targets


def check_correctness(ray, targets):
    """Return a list of correctness failures for the gate scene."""
    failures = []

    nearest_id = select_nearest_id(ray, targets)
    if nearest_id != "layer-0":
        failures.append(
            f"select_nearest_id selected {nearest_id!r}, "
            f"expected 'layer-0'")

    decision = decide(ray, targets)
    if decision.selected_id != "layer-0" or decision.reason != "selected":
        failures.append(
            f"decide selected {decision.selected_id!r} "
            f"({decision.reason}), expected 'layer-0'")

    report = select_interaction_target(ray, targets)
    if report.selected_id != "layer-0":
        failures.append(
            f"select_interaction_target selected {report.selected_id!r}, "
            f"expected 'layer-0'")

    legacy = select_legacy_target(ray, targets)
    if legacy != "layer-9":
        failures.append(
            f"legacy baseline returned {legacy!r}, expected the buggy "
            f"farthest 'layer-9' witness")

    # A slightly swept sight line that still crosses the stack must always
    # land on layer-0.
    for frame in range(360):
        angle = 2.0 * math.pi * frame / 360.0
        swept = Ray((0.0, 0.0, 0.0),
                    (0.02 * math.sin(angle), 1.0,
                     0.02 * math.cos(angle)))
        result = select_nearest_id(swept, targets)
        if result != "layer-0":
            failures.append(
                f"swept frame {frame} selected {result!r}")
            break
    return failures


def _time_calls(fn, frames):
    start = time.perf_counter()
    sink = None
    for _ in range(frames):
        sink = fn()
    return time.perf_counter() - start, sink


def benchmark_ratio(ray, targets, frames, runs):
    """Interleaved best-of-runs timing: corrected kernel vs legacy scan."""
    new_times = []
    legacy_times = []

    for _ in range(WARMUP):
        select_nearest_id(ray, targets)
        select_legacy_target(ray, targets)

    for round_index in range(runs):
        # Alternate which variant runs first to balance load drift.
        if round_index % 2 == 0:
            legacy_elapsed, _ = _time_calls(
                lambda: select_legacy_target(ray, targets), frames)
            new_elapsed, _ = _time_calls(
                lambda: select_nearest_id(ray, targets), frames)
        else:
            new_elapsed, _ = _time_calls(
                lambda: select_nearest_id(ray, targets), frames)
            legacy_elapsed, _ = _time_calls(
                lambda: select_legacy_target(ray, targets), frames)
        legacy_times.append(legacy_elapsed)
        new_times.append(new_elapsed)

    best_legacy = min(legacy_times)
    best_new = min(new_times)
    round_ratios = [new / old for new, old in zip(new_times, legacy_times)]
    return {
        "legacy_best_us": best_legacy * 1e6 / frames,
        "new_best_us": best_new * 1e6 / frames,
        "legacy_median_us": statistics.median(legacy_times) * 1e6 / frames,
        "new_median_us": statistics.median(new_times) * 1e6 / frames,
        "ratio_best": best_new / best_legacy,
        "ratio_median": statistics.median(round_ratios),
        "round_ratios": round_ratios,
    }


def benchmark_report_path(ray, targets, frames=20_000):
    """Time the rich audit/table path (reference only, not gated)."""
    log = SelectionLog(capacity=120)
    for _ in range(500):
        select_interaction_target(ray, targets, frame=0, log=log)
    start = time.perf_counter()
    for frame in range(frames):
        select_interaction_target(ray, targets, frame=frame, log=log)
    elapsed = time.perf_counter() - start
    return elapsed * 1e6 / frames


def scaling_table(frames=10_000):
    """Report per-frame kernel cost for denser overlapping stacks."""
    rows = []
    for count in (10, 20, 50, 100):
        ray, targets = build_layer_scene(count=count, seed=11)
        for _ in range(200):
            decide(ray, targets)
        best = float("inf")
        for _ in range(5):
            elapsed, _ = _time_calls(lambda: decide(ray, targets), frames)
            best = min(best, elapsed)
        rows.append((count, best * 1e6 / frames))
    return rows


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    frames = int(argv[0]) if len(argv) > 0 else DEFAULT_FRAMES
    max_ratio = float(argv[1]) if len(argv) > 1 else DEFAULT_MAX_RATIO
    runs = int(argv[2]) if len(argv) > 2 else DEFAULT_RUNS

    ray, targets = build_layer_scene()

    print("Interaction selection performance gate")
    print(f"  workload      : {LAYER_COUNT} overlapping layers on one "
          f"sight ray (registration shuffled)")
    print(f"  frames/run    : {frames}")
    print(f"  runs          : {runs} interleaved best-of")
    print(f"  ratio budget  : new/legacy <= {max_ratio:.2f}")

    failures = check_correctness(ray, targets)
    if failures:
        print("\nCORRECTNESS FAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("  correctness   : PASS (new -> layer-0 nearest; "
          "legacy witness -> layer-9 farthest)")

    stats = benchmark_ratio(ray, targets, frames, runs)
    print("\n  per-frame decision cost (best total / frames):")
    print(f"    legacy (current buggy query): "
          f"{stats['legacy_best_us']:.3f} us "
          f"(median {stats['legacy_median_us']:.3f})")
    print(f"    new    (nearest-visible)   : "
          f"{stats['new_best_us']:.3f} us "
          f"(median {stats['new_median_us']:.3f})")
    print(f"    ratio best-of : {stats['ratio_best']:.4f} "
          f"(budget {max_ratio:.2f})")
    print(f"    ratio median  : {stats['ratio_median']:.4f}")
    print("    round ratios  : "
          + ", ".join(f"{ratio:.3f}" for ratio in stats["round_ratios"]))

    report_us = benchmark_report_path(ray, targets)
    print(f"\n  rich audit path (ordered hits + log): {report_us:.3f} us "
          f"[reference, not gated]")

    print("\n  scaling (decide kernel, best-of-5):")
    for count, per_frame_us in scaling_table():
        print(f"    {count:3d} layers: {per_frame_us:7.3f} us/frame")

    if stats["ratio_best"] > max_ratio:
        print(f"\nGATE FAILED: ratio {stats['ratio_best']:.4f} > "
              f"{max_ratio:.2f}")
        return 1

    print(f"\nGATE PASSED: ratio {stats['ratio_best']:.4f} <= "
          f"{max_ratio:.2f}; misselection rate on the gated scene: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
