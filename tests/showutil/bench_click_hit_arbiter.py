#!/usr/bin/env python3
"""Performance gate for ClickHitArbiter.

The baseline models the common pre-fix input path: collect every rectangle
under the pointer, sort the overlapping candidates by visual order, and take
the first item.  The arbiter uses one streaming maximum pass and returns a
validated Decision.

Run:
    python3 tests/showutil/bench_click_hit_arbiter.py
"""

import statistics
import sys
import time
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "direct" / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from showutil.ClickHitArbiter import ClickHitArbiter, make_surface  # noqa: E402


ITERATIONS = 100_000
ROUNDS = 7
RATIO_LIMIT = 1.05
CENTER_FRAME = (-0.1, 0.1, -0.1, 0.1)


def build_ten_layers():
    return [
        make_surface(f"layer-{index}", CENTER_FRAME, order=index, sequence=index)
        for index in range(10)
    ]


def legacy_sorted_arbitration(candidates, x, y):
    """Existing-style collect, sort by visual key, and select the first."""

    hits = []
    for surface in candidates:
        left, right, bottom, top = surface.frame
        if x >= left and x <= right and y >= bottom and y <= top:
            hits.append(surface)
    if not hits:
        return None

    def sort_key(surface):
        left, right, bottom, top = surface.frame
        area = (right - left) * (top - bottom)
        return (surface.order, -area, surface.sequence)

    return sorted(hits, key=sort_key, reverse=True)[0]


def time_call(function, candidates):
    started = time.perf_counter()
    for _ in range(ITERATIONS):
        function(candidates, 0.0, 0.0)
    return time.perf_counter() - started


def main():
    candidates = build_ten_layers()
    arbiter = ClickHitArbiter()
    new_call = lambda surfaces, x, y: arbiter.resolve(surfaces, x, y)

    for _ in range(20_000):
        legacy_sorted_arbitration(candidates, 0.0, 0.0)
        new_call(candidates, 0.0, 0.0)

    baseline_times = []
    new_times = []
    for _ in range(ROUNDS):
        baseline_times.append(time_call(legacy_sorted_arbitration, candidates))
        new_times.append(time_call(new_call, candidates))

    baseline_min = min(baseline_times)
    new_min = min(new_times)
    baseline_median = statistics.median(baseline_times)
    new_median = statistics.median(new_times)
    ratio_min = new_min / baseline_min
    ratio_median = new_median / baseline_median

    print(f"iterations_per_round={ITERATIONS} rounds={ROUNDS} layers=10")
    print(f"legacy_sorted min={baseline_min:.6f}s median={baseline_median:.6f}s")
    print(f"ClickHitArbiter min={new_min:.6f}s median={new_median:.6f}s")
    print(f"ratio min={ratio_min:.4f} median={ratio_median:.4f} limit={RATIO_LIMIT:.2f}")

    if ratio_min > RATIO_LIMIT:
        print("PERFORMANCE_GATE_FAIL")
        return 1
    print("PERFORMANCE_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
