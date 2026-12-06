"""Tests for the LightProbeGrid tetrahedral probe interpolation.

Covers the required behaviour:

- the per-frame "probe - position - weight - owning tetrahedron" table;
- continuous barycentric weights across shared tetrahedron faces;
- out-of-bounds fallback with clamped, renormalized weights;
- all-zero / degenerate weight detection;
- deleted-probe invalidation;
- an object crossing several tetrahedra;
- temporal smoothing and jump statistics;
- the 10k-object query budget (<= 1 ms per frame).

These tests are pure math: they do not create a graphics pipe or window.
"""

import math
import time

import pytest

from panda3d import core


# Flag / reason bit values mirror the enums in
# panda/src/pgraph/lightProbeGrid.h.  Interrogate also exports the enumerator
# names on the core module; the literals keep the tests usable either way.
LPQF = {
    name: getattr(core, name, value)
    for name, value in {
        "LPQF_NONE": 0,
        "LPQF_IN_TETRA": 1 << 0,
        "LPQF_ON_BOUNDARY": 1 << 1,
        "LPQF_OUTSIDE": 1 << 2,
        "LPQF_WEIGHTS_CLAMPED": 1 << 3,
        "LPQF_ZERO_WEIGHTS": 1 << 4,
        "LPQF_DELETED_REFERENCE": 1 << 5,
        "LPQF_NEAREST_PROBE_FALLBACK": 1 << 6,
        "LPQF_NO_PROBES": 1 << 7,
        "LPQF_SMOOTHED": 1 << 8,
    }.items()
}

LPFB = {
    name: getattr(core, name, value)
    for name, value in {
        "LPFB_NONE": 0,
        "LPFB_CLAMPED_TETRA": 1,
        "LPFB_NEAREST_PROBE": 2,
        "LPFB_AMBIENT": 3,
    }.items()
}


def point(x, y, z):
    return core.LPoint3(float(x), float(y), float(z))


def color(r, g, b, a=1.0):
    return core.LColor(float(r), float(g), float(b), float(a))


def color_distance(c1, c2):
    return math.sqrt(sum((c1[i] - c2[i]) ** 2 for i in range(3)))


def assert_color_close(c1, c2, eps=1e-5):
    assert color_distance(c1, c2) < eps, (tuple(c1), tuple(c2))


def make_position_array(points):
    arr = core.PTA_LVecBase3.empty_array(len(points))
    for i, (x, y, z) in enumerate(points):
        arr[i] = core.LVecBase3(float(x), float(y), float(z))
    return arr


def run_frame(grid, points, dt=1.0 / 60.0, object_ids=None):
    """Run one per-frame table update and return the grid's table."""
    positions = make_position_array(points)
    if object_ids is None:
        grid.update_queries(positions, dt)
    else:
        ids = core.PTA_int.empty_array(len(object_ids))
        for i, object_id in enumerate(object_ids):
            ids[i] = int(object_id)
        grid.update_queries(positions, ids, dt)
    return grid.get_table()


def build_diamond_scene(grid):
    """Two tetrahedra sharing the face (A, B, C) in the plane y = 0.

    A=(0,0,0) red, B=(2,0,0) green, C=(0,0,2) blue are the shared face;
    D0=(0,-2,0) yellow is the apex of tetra 0 (y < 0) and
    D1=(0, 2,0) cyan is the apex of tetra 1 (y > 0).
    """
    a = grid.add_probe(point(0, 0, 0), color(1, 0, 0), "A")
    b = grid.add_probe(point(2, 0, 0), color(0, 1, 0), "B")
    c = grid.add_probe(point(0, 0, 2), color(0, 0, 1), "C")
    d0 = grid.add_probe(point(0, -2, 0), color(1, 1, 0), "D0")
    d1 = grid.add_probe(point(0, 2, 0), color(0, 1, 1), "D1")
    t0 = grid.add_tetrahedron(a, b, c, d0)
    t1 = grid.add_tetrahedron(a, b, c, d1)
    return {"A": a, "B": b, "C": c, "D0": d0, "D1": d1, "t0": t0, "t1": t1}


def assert_row_weights_valid(record, eps=1e-4):
    count = record.get_weight_count()
    assert count in (1, 4)
    weights = [record.get_weight_value(i) for i in range(count)]
    assert all(math.isfinite(w) for w in weights)
    assert all(w >= -1e-6 for w in weights)
    assert abs(sum(weights) - 1.0) < eps
    for i in range(count):
        assert record.get_probe_id(i) >= 0


# ---------------------------------------------------------------------------
# Structural requirement: the probe/position/weight/tetrahedron table.
# ---------------------------------------------------------------------------

def test_query_table_is_filled_every_frame_with_full_rows():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    build_diamond_scene(grid)

    points = [(0.2, -0.4, 0.2), (0.7, 0.0, 0.7), (0.2, 0.4, 0.2),
              (1.0, -0.2, 0.1), (0.1, 0.2, 1.0)]
    table = run_frame(grid, points)

    assert isinstance(table, core.ProbeQueryTable)
    assert table.size() == len(points)
    assert grid.get_table_size() == len(points)
    assert grid.get_table().size() == table.size()

    version = grid.get_structure_version()
    for i, (x, y, z) in enumerate(points):
        record = table.get_row(i)
        assert record.is_valid()
        assert table.get_object_id(i) == i
        assert record.get_object_id() == i
        pos = table.get_position(i)
        assert abs(pos[0] - x) < 1e-6
        assert abs(pos[1] - y) < 1e-6
        assert abs(pos[2] - z) < 1e-6
        assert table.get_structure_version(i) == version
        assert record.get_structure_version() == version
        assert_row_weights_valid(record)
        if record.get_weight_count() == 4:
            assert record.get_tetra_id() >= 0
            assert table.get_tetra_id(i) == record.get_tetra_id()

    # A second frame overwrites every row with the new positions.
    moved = [(0.7, y, 0.7) for y in (-0.5, -0.25, 0.0, 0.25, 0.5)]
    table2 = run_frame(grid, moved)
    assert table2.size() == table.size() == 5
    assert abs(table2.get_position(0)[1] - (-0.5)) < 1e-6
    assert abs(table2.get_position(4)[1] - 0.5) < 1e-6

    # Explicit object ids are carried into the table rows.
    ids = [100, 200, 300, 400, 500]
    table3 = run_frame(grid, moved, object_ids=ids)
    assert [table3.get_object_id(i) for i in range(5)] == ids


def test_scalar_query_returns_independent_record():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    build_diamond_scene(grid)
    record = grid.query(42, point(0.7, 0.0, 0.7), 1.0 / 60.0)
    assert isinstance(record, core.ProbeQueryRecord)
    assert record.get_object_id() == 42
    assert record.is_valid()
    assert_row_weights_valid(record)


# ---------------------------------------------------------------------------
# Boundary 1: point outside every tetrahedron -> out-of-bounds fallback.
# ---------------------------------------------------------------------------

def test_point_outside_tetrahedron_uses_clamped_fallback():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    a = grid.add_probe(point(0, 0, 0), color(1, 0, 0))
    b = grid.add_probe(point(1, 0, 0), color(0, 1, 0))
    c = grid.add_probe(point(0, 1, 0), color(0, 0, 1))
    d = grid.add_probe(point(0, 0, 1), color(1, 1, 1))
    tetra_id = grid.add_tetrahedron(a, b, c, d)

    table = run_frame(grid, [(10.0, 10.0, 10.0)])
    record = table.get_row(0)

    assert record.has_flag(LPQF["LPQF_OUTSIDE"])
    assert record.has_flag(LPQF["LPQF_WEIGHTS_CLAMPED"])
    assert record.get_fallback_reason() == LPFB["LPFB_CLAMPED_TETRA"]
    assert record.get_tetra_id() == tetra_id
    assert record.get_weight_count() == 4
    assert_row_weights_valid(record)

    # The interpolated color is exactly the clamped-weight combination.
    weights = [record.get_weight_value(i) for i in range(4)]
    probes = [a, b, c, d]
    expected = color(0, 0, 0)
    for w, pid in zip(weights, probes):
        probe_color = grid.get_probe_color(pid)
        for channel in range(3):
            expected[channel] += w * probe_color[channel]
    assert_color_close(record.get_raw_color(), expected, eps=1e-5)

    stats = grid.get_jump_stats()
    assert stats.get_outside_count() >= 1
    assert stats.get_weight_clamp_count() >= 1
    assert stats.get_query_count() == 1

    # The stateless solver reports negative raw weights outside the tetra.
    solution = core.LightProbeGrid.solve_tetra_weights(
        point(10, 10, 10), point(0, 0, 0), point(1, 0, 0),
        point(0, 1, 0), point(0, 0, 1), 1e-6)
    assert solution.is_valid()
    assert not solution.is_inside()
    assert solution.get_negative_count() >= 1
    clamped_sum = sum(solution.get_clamped_weight(i) for i in range(4))
    assert abs(clamped_sum - 1.0) < 1e-5


def test_outside_fallback_is_continuous_across_face():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    grid.add_probe(point(0, 0, 0), color(1, 0, 0))
    grid.add_probe(point(1, 0, 0), color(0, 1, 0))
    grid.add_probe(point(0, 1, 0), color(0, 0, 1))
    grid.add_probe(point(0, 0, 1), color(1, 1, 1))
    grid.add_tetrahedron(0, 1, 2, 3)

    # Cross the face ABC (z = 0) at an interior point (0.2, 0.2, z).
    inside = run_frame(grid, [(0.2, 0.2, 1e-3)]).get_row(0).get_raw_color()
    on_face = run_frame(grid, [(0.2, 0.2, 0.0)]).get_row(0).get_raw_color()
    outside = run_frame(grid, [(0.2, 0.2, -1e-3)]).get_row(0).get_raw_color()

    assert color_distance(inside, on_face) < 0.02
    assert color_distance(outside, on_face) < 0.02
    assert color_distance(inside, outside) < 0.02


# ---------------------------------------------------------------------------
# Boundary 2: all weights zero (degenerate / zero-volume tetrahedron).
# ---------------------------------------------------------------------------

def test_all_zero_weights_degenerate_tetra_falls_back_to_nearest_probe():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    same = point(0.5, 0.5, 0.5)
    probe_ids = [
        grid.add_probe(same, color(1, 0, 0)),
        grid.add_probe(same, color(0, 1, 0)),
        grid.add_probe(same, color(0, 0, 1)),
        grid.add_probe(same, color(1, 1, 1)),
    ]
    grid.add_tetrahedron(*probe_ids)

    solution = core.LightProbeGrid.solve_tetra_weights(
        same, same, same, same, same, 1e-6)
    assert not solution.is_valid()
    assert solution.is_all_zero()
    assert [solution.get_raw_weight(i) for i in range(4)] == [0.0] * 4

    record = run_frame(grid, [(0.5, 0.5, 0.5)]).get_row(0)
    assert record.has_flag(LPQF["LPQF_ZERO_WEIGHTS"])
    assert record.has_flag(LPQF["LPQF_NEAREST_PROBE_FALLBACK"])
    assert record.get_fallback_reason() == LPFB["LPFB_NEAREST_PROBE"]
    assert record.get_weight_count() == 1
    assert record.get_probe_id(0) == probe_ids[0]
    assert_color_close(record.get_smoothed_color(), color(1, 0, 0))

    stats = grid.get_jump_stats()
    assert stats.get_zero_weight_count() >= 1
    assert stats.get_nearest_probe_fallback_count() >= 1


# ---------------------------------------------------------------------------
# Boundary 3: a probe is deleted -> invalidation detection and fallback.
# ---------------------------------------------------------------------------

def test_deleted_probe_is_detected_and_row_is_invalidated():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    scene = build_diamond_scene(grid)

    version_before = grid.get_structure_version()
    first = run_frame(grid, [(0.2, -0.3, 0.2)]).get_row(0)
    assert first.get_tetra_id() == scene["t0"]
    assert first.has_flag(LPQF["LPQF_IN_TETRA"])
    assert table_version(first) == version_before

    assert grid.remove_probe(scene["D0"]) is True
    assert grid.is_probe_valid(scene["D0"]) is False
    assert grid.has_probe(scene["D0"]) is True  # tombstone slot retained
    assert grid.get_num_deleted_probes() == 1
    assert grid.remove_probe(scene["D0"]) is False

    version_after = grid.get_structure_version()
    assert version_after > version_before

    second = run_frame(grid, [(0.2, -0.3, 0.2)]).get_row(0)
    assert second.has_flag(LPQF["LPQF_DELETED_REFERENCE"])
    # The stale tetrahedron that owned the region must not be used.
    assert second.get_tetra_id() != scene["t0"]
    assert second.is_valid()
    assert_row_weights_valid(second)

    stats = grid.get_jump_stats()
    assert stats.get_deleted_probe_count() >= 1
    assert run_frame(grid, [(0.2, -0.3, 0.2)]).get_row(0).get_structure_version() \
        == version_after


def test_deleted_vertex_in_single_tetra_forces_nearest_probe_fallback():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    ids = [
        grid.add_probe(point(0, 0, 0), color(1, 0, 0)),
        grid.add_probe(point(1, 0, 0), color(0, 1, 0)),
        grid.add_probe(point(0, 1, 0), color(0, 0, 1)),
        grid.add_probe(point(0, 0, 1), color(1, 1, 1)),
    ]
    tetra_id = grid.add_tetrahedron(*ids)

    before = grid.query(1, point(0.2, 0.2, 0.2))
    assert before.get_tetra_id() == tetra_id

    assert grid.remove_probe(ids[3]) is True
    after = grid.query(1, point(0.2, 0.2, 0.2))

    assert after.has_flag(LPQF["LPQF_DELETED_REFERENCE"])
    assert after.has_flag(LPQF["LPQF_NEAREST_PROBE_FALLBACK"])
    assert after.get_fallback_reason() == LPFB["LPFB_NEAREST_PROBE"]
    assert after.get_tetra_id() == -1
    assert after.get_weight_count() == 1
    assert after.get_probe_id(0) in ids[:3]
    assert grid.get_jump_stats().get_deleted_probe_count() >= 1


def test_clearing_all_probes_uses_ambient_fallback_color():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    build_diamond_scene(grid)
    grid.set_fallback_color(color(0.1, 0.2, 0.3, 1.0))
    grid.clear_probes()

    record = run_frame(grid, [(0.0, 0.0, 0.0)]).get_row(0)
    assert record.has_flag(LPQF["LPQF_NO_PROBES"])
    assert record.get_fallback_reason() == LPFB["LPFB_AMBIENT"]
    assert_color_close(record.get_color(), color(0.1, 0.2, 0.3, 1.0))
    assert grid.get_jump_stats().get_ambient_fallback_count() >= 1


def table_version(record):
    return record.get_structure_version()


# ---------------------------------------------------------------------------
# Boundary 4: one object crossing multiple tetrahedra over successive frames.
# ---------------------------------------------------------------------------

def test_object_crosses_multiple_tetrahedra_with_switch_stats():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    scene = build_diamond_scene(grid)
    grid.reset_jump_stats()

    tetra_ids_seen = set()
    records = []
    step_count = 36
    for frame in range(step_count + 1):
        y = -0.9 + 1.8 * frame / step_count
        record = grid.query(7, point(0.7, y, 0.7), 1.0 / 60.0)
        tetra_ids_seen.add(record.get_tetra_id())
        records.append(record)

    assert scene["t0"] in tetra_ids_seen
    assert scene["t1"] in tetra_ids_seen
    stats = grid.get_jump_stats()
    assert stats.get_tetra_switch_count() >= 1
    assert stats.get_query_count() == step_count + 1

    for record in records:
        assert record.is_valid()
        assert_row_weights_valid(record)

    # The raw color changes smoothly across the shared face: the largest
    # frame-to-frame luma step along the sweep stays well below a hard jump.
    def luma(c):
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    max_step = max(
        abs(luma(records[i].get_raw_color()) -
            luma(records[i - 1].get_raw_color()))
        for i in range(1, len(records)))
    assert max_step < 0.05


# ---------------------------------------------------------------------------
# Smoothing and jump statistics.
# ---------------------------------------------------------------------------

def test_jump_detection_and_temporal_smoothing():
    grid = core.LightProbeGrid()  # smoothing enabled, tau = 0.08 s
    grid.set_jump_threshold(0.1)
    grid.add_probe(point(0, 0, 0), color(0, 0, 0))
    grid.add_probe(point(1, 0, 0), color(1, 1, 1))
    grid.add_probe(point(0, 1, 0), color(1, 0, 0))
    grid.add_probe(point(0, 0, 1), color(0, 0, 1))
    grid.add_tetrahedron(0, 1, 2, 3)
    grid.reset_jump_stats()

    first = grid.query(1, point(0.01, 0.01, 0.01), 1.0 / 60.0)
    second = grid.query(1, point(0.99, 0.01, 0.01), 1.0 / 60.0)

    assert second.get_jump_delta() > 0.5
    stats = grid.get_jump_stats()
    assert stats.get_jump_count() >= 1
    assert stats.get_max_jump() > 0.5
    assert stats.get_last_jump() > 0.5

    # Temporal smoothing damps the abrupt change on the output signal.
    assert second.has_flag(LPQF["LPQF_SMOOTHED"])
    assert second.get_smoothed_jump_delta() < second.get_jump_delta()
    assert stats.get_max_smoothed_jump() < stats.get_max_jump()

    # After settling at the new position the smoothed color converges and
    # stays finite.
    for _ in range(90):
        settled = grid.query(1, point(0.99, 0.01, 0.01), 1.0 / 60.0)
    for channel in range(4):
        assert math.isfinite(settled.get_smoothed_color()[channel])
    assert color_distance(settled.get_smoothed_color(),
                          settled.get_raw_color()) < 0.02

    grid.reset_jump_stats()
    fresh = grid.get_jump_stats()
    assert fresh.get_query_count() == 0
    assert fresh.get_jump_count() == 0
    assert fresh.get_max_jump() == 0.0


def test_disabling_smoothing_returns_raw_colors():
    grid = core.LightProbeGrid()
    grid.set_smoothing_enabled(False)
    grid.add_probe(point(0, 0, 0), color(0, 0, 0))
    grid.add_probe(point(1, 0, 0), color(1, 1, 1))
    grid.add_probe(point(0, 1, 0), color(1, 0, 0))
    grid.add_probe(point(0, 0, 1), color(0, 0, 1))
    grid.add_tetrahedron(0, 1, 2, 3)
    record = grid.query(3, point(0.5, 0.25, 0.25))
    assert not record.has_flag(LPQF["LPQF_SMOOTHED"])
    assert color_distance(record.get_smoothed_color(),
                          record.get_raw_color()) == 0.0
    assert record.get_color() == record.get_smoothed_color()


def test_stats_format_reports_all_counters():
    grid = core.LightProbeGrid()
    build_diamond_scene(grid)
    run_frame(grid, [(0.2, -0.3, 0.2), (0.7, 0.0, 0.7)])
    text = grid.get_jump_stats().format()
    assert "ProbeJumpStats" in text
    assert "queries=2" in text
    assert "tetra_switches=0" in text
    assert "ProbeJumpStats" in str(grid.get_jump_stats())


# ---------------------------------------------------------------------------
# Performance gate: 10,000 object queries in one per-frame batch <= 1 ms.
# ---------------------------------------------------------------------------

def build_cube_grid():
    """Eight cube corners and the six-tetra diagonal decomposition."""
    grid = core.LightProbeGrid()
    corners = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ]
    for i, (x, y, z) in enumerate(corners):
        grid.add_probe(point(x, y, z),
                       color((i * 7) % 8 / 8.0,
                             (i * 3) % 8 / 8.0,
                             (i * 5) % 8 / 8.0))
    tetrahedra = [
        (0, 1, 2, 6), (0, 1, 5, 6),
        (0, 3, 2, 6), (0, 3, 7, 6),
        (0, 4, 5, 6), (0, 4, 7, 6),
    ]
    for tetra in tetrahedra:
        grid.add_tetrahedron(*tetra)
    return grid


def make_10k_positions(count=10000):
    points = []
    seed = 1234567
    for _ in range(count):
        values = []
        for _ in range(3):
            seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
            values.append((seed % 10000) / 10000.0 * 2.2 - 0.6)
        points.append(tuple(values))
    return points


def test_10k_object_probe_queries_budget_1ms():
    grid = build_cube_grid()
    positions = make_position_array(make_10k_positions(10000))

    # Warm up: table/state allocation and any lazy caches.
    for _ in range(5):
        grid.update_queries(positions, 1.0 / 60.0)

    samples_ms = []
    for _ in range(31):
        start_ns = time.perf_counter_ns()
        grid.update_queries(positions, 1.0 / 60.0)
        elapsed_ns = time.perf_counter_ns() - start_ns
        samples_ms.append(elapsed_ns / 1_000_000.0)

    samples_ms.sort()
    best_ms = samples_ms[0]
    median_ms = samples_ms[len(samples_ms) // 2]
    worst_ms = samples_ms[-1]
    print(f"\n[lightprobe perf] 10000 queries / 6 tetra: "
          f"best={best_ms:.4f} ms median={median_ms:.4f} ms "
          f"worst={worst_ms:.4f} ms")

    # Sanity: every row was actually produced.
    table = grid.get_table()
    assert table.size() == 10000
    assert grid.get_jump_stats().get_query_count() >= 5 * 10000 + 31 * 10000

    assert median_ms < 1.0, (
        f"10k probe queries took {median_ms:.3f} ms median "
        f"(best {best_ms:.3f}, worst {worst_ms:.3f}); budget is 1 ms")
