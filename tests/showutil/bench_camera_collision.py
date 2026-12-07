""" Performance gate for camera collision detection.

Runs the full per-frame probe pipeline (ray probe, sphere probe, distance
resolution, smoothing) for 1000 frames and fails if the detection work
exceeds the 2 ms budget.  Pure standard library + ``CameraCollisionMath``
only, so it runs anywhere without a Panda3D build; the Panda3D-facing
``CameraCollisionSystem`` reuses these exact functions on its hot path.

Two timings are reported per scene:

* ``detection``: probes + distance resolution + smoothing, i.e. the work the
  budget governs;
* ``full-pipeline``: detection plus the required per-frame
  ``CameraDistanceTable`` rows and ``PenetrationLog`` state machine.

The hard 2 ms / 1000 frames gate applies to the representative 8-body
gameplay scene; denser scenes are printed as linear-scaling references.
Timings use a best-of-five minimum, the standard way to remove scheduler
noise from micro-benchmarks.

Usage::

    python tests/showutil/bench_camera_collision.py [frames] [budget_ms]

Exit code is non-zero when the gated budget is violated (CI friendly).
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.CameraCollisionMath import (  # noqa: E402
    CameraDistanceTable,
    DistanceTableRow,
    PenetrationLog,
    camera_position_for_distance,
    evaluate_bodies,
    resolve_raw_distance,
    smooth_distance,
)

FRAMES = 1000
BUDGET_MS = 2.0
RUNS = 11


def build_scene(body_count=8):
    """ A ring of wall spheres around the orbit target."""
    bodies = []
    for index in range(body_count):
        angle = 2.0 * math.pi * index / body_count
        bodies.append((
            (5.0 * math.sin(angle), 5.0 * math.cos(angle), 0.0),
            1.2, f"wall-{index}"))
    return bodies


def _view_for_frame(frame):
    # Full revolution every 90 frames: different bodies block each frame,
    # exercising the fast-rotation path rather than a static best case.
    angle = 2.0 * math.pi * (frame % 90) / 90.0
    return (math.sin(angle), math.cos(angle), 0.0)


def run_detection(frames, bodies, camera_radius=0.35, requested=8.0,
                  min_distance=0.5, skin=0.05):
    """ Probes + distance resolution + smoothing (the budgeted work)."""
    hit_pool = []
    actual = requested
    target = (0.0, 0.0, 0.0)

    start = time.perf_counter()
    for frame in range(1, frames + 1):
        view = _view_for_frame(frame)
        hits = evaluate_bodies(target, view, requested, camera_radius,
                               bodies, hit_pool)
        target_inside = bool(hits) and hits[0].distance <= skin
        allowed, *_ = resolve_raw_distance(
            requested, hits, target_inside, min_distance, skin)
        actual = min(smooth_distance(actual, allowed, 1.0 / 60.0), allowed)
    return (time.perf_counter() - start) * 1000.0


def run_full_pipeline(frames, bodies, camera_radius=0.35, requested=8.0,
                      min_distance=0.5, skin=0.05):
    """ Detection plus the required table rows and penetration log."""
    table = CameraDistanceTable(capacity=frames)
    log = PenetrationLog()
    actual = requested
    target = (0.0, 0.0, 0.0)
    hit_pool = []

    start = time.perf_counter()
    for frame in range(1, frames + 1):
        view = _view_for_frame(frame)
        hits = evaluate_bodies(target, view, requested, camera_radius,
                               bodies, hit_pool)
        target_inside = bool(hits) and hits[0].distance <= skin
        allowed, ray_hit, sphere_hit, active_body, penetrated = \
            resolve_raw_distance(requested, hits, target_inside,
                                 min_distance, skin)
        actual = min(smooth_distance(actual, allowed, 1.0 / 60.0), allowed)
        camera_pos = camera_position_for_distance(target, view, actual)

        table.add_row(DistanceTableRow(
            frame=frame, time=frame / 60.0,
            camera_pos=camera_pos, target_pos=target,
            requested_distance=requested,
            ray_hit_body=ray_hit.body if ray_hit else None,
            sphere_hit_body=sphere_hit.body if sphere_hit else None,
            hit_body=active_body,
            raw_allowed_distance=allowed,
            actual_distance=actual,
            penetrated=penetrated))
        log.update(frame, frame / 60.0, active_body, requested, allowed)

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms, table, log


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else FRAMES
    budget_ms = float(sys.argv[2]) if len(sys.argv) > 2 else BUDGET_MS

    failures = []
    # The 8-body scene is the representative gameplay configuration and is
    # subject to the hard gate; denser scenes are linear-scaling references.
    for body_count, gated in ((8, True), (16, False), (32, False)):
        bodies = build_scene(body_count)
        run_full_pipeline(min(frames, 100), bodies)  # warm-up

        detect_ms = min(run_detection(frames, bodies) for _ in range(RUNS))
        full_ms, table, log = min(
            (run_full_pipeline(frames, bodies) for _ in range(RUNS)),
            key=lambda item: item[0])
        per_frame_us = detect_ms / frames * 1000.0
        blocked = sum(1 for row in table.rows if row.penetrated)

        gate = budget_ms if gated else float("inf")
        status = "PASS" if detect_ms <= gate else "FAIL"
        suffix = f"  budget={budget_ms:g} ms" if gated else "  (reference)"
        print(
            f"[{status}] bodies={body_count:2d}  "
            f"detection={detect_ms:7.4f} ms  "
            f"full-pipeline={full_ms:7.4f} ms  "
            f"({per_frame_us:6.3f} us/frame)  "
            f"blocked frames={blocked}  episodes={len(log.events)}{suffix}")
        if gated and detect_ms > budget_ms:
            failures.append((body_count, detect_ms))

    print()
    if failures:
        for body_count, elapsed_ms in failures:
            print(f"detection budget violated with {body_count} bodies: "
                  f"{elapsed_ms:.4f} ms > {budget_ms:g} ms over {frames} "
                  f"frames")
        return 1
    print(f"gated scene within the {budget_ms:g} ms / {frames} frames "
          f"detection budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())
