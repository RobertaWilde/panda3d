#!/usr/bin/env python3
"""Performance and visibility gate for adaptive camera-zoom clipping.

Run as a script; it exits non-zero if either acceptance criterion fails:

* the corrected per-frame path costs more than ``1.05x`` the current
  fixed-plane path on the same zoom sweep and scene workload;
* the corrected planes miss even one object that the reference (unbounded
  far plane) frustum says should have been visible.

The workload is a complete per-frame zoom update plus frustum culling for
all scene objects, which is how the clipping change is paid for in a real
renderer.  A separate update-only timing is printed for diagnosis but is
not gated, because the update itself is O(1) and tiny compared with culling.

Usage::

    python tests/showutil/bench_camera_zoom_visibility.py [frames] [max_ratio] [runs]

Only the standard library and ``showutil.CameraZoomMath`` are required, so
the gate runs without a Panda3D build.
"""

from __future__ import annotations

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..",
                                "direct", "src"))

from showutil.CameraZoomMath import (  # noqa: E402
    CameraPose,
    ClipFrustum,
    ClipPlanes,
    SceneObject,
    Sphere,
    audit_visibility,
    compute_clip_values,
    legacy_clip_values,
)

DEFAULT_FRAMES = 180
DEFAULT_MAX_RATIO = 1.05
DEFAULT_RUNS = 7
OBJECT_COUNT = 1000
SCENE_RADIUS = 10.0
OBJECT_RADIUS = 0.12
FOV = 90.0


def build_scene(count=OBJECT_COUNT, radius=SCENE_RADIUS, seed=11):
    rng = random.Random(seed)
    objects = []
    for index in range(count):
        direction = (rng.uniform(-1.0, 1.0),
                     rng.uniform(-1.0, 1.0),
                     rng.uniform(-1.0, 1.0))
        length = math.sqrt(sum(v * v for v in direction)) or 1.0
        r = radius * (1.0 if index % 50 == 0 else rng.random() ** 0.333333)
        center = tuple(r * v / length for v in direction)
        objects.append(SceneObject(f"object-{index}", center,
                                   OBJECT_RADIUS))
    return Sphere((0.0, 0.0, 0.0), radius), objects


def build_frames(frames):
    """Log-spaced dolly distances from on top of the target to far away."""
    if frames <= 1:
        return [SCENE_RADIUS * 1000.0]
    low = math.log10(0.01)
    high = math.log10(1e7)
    return [10.0 ** (low + (high - low) * i / (frames - 1))
            for i in range(frames)]


def pose_at(distance):
    return CameraPose((-distance, 0.0, 0.0), (1.0, 0.0, 0.0),
                      (0.0, 0.0, 1.0))


def frame_workload(scene, objects, distances, adaptive):
    total_visible = 0
    compute = compute_clip_values if adaptive else legacy_clip_values
    for distance in distances:
        pose = pose_at(distance)
        near, far, _sn, _sf, _nf, _d, _limited = compute(
            pose.position, scene)
        frustum = ClipFrustum(pose, FOV, FOV, near, far)
        for obj in objects:
            if frustum.intersects_sphere(obj.center, obj.radius):
                total_visible += 1
    return total_visible


def update_workload(scene, distances, adaptive):
    compute = compute_clip_values if adaptive else legacy_clip_values
    total = 0.0
    for distance in distances:
        total += compute((-distance, 0.0, 0.0), scene)[1]
    return total


def timed(fn, *args, runs=DEFAULT_RUNS):
    samples = []
    result = None
    for _ in range(runs):
        start = time.perf_counter()
        result = fn(*args)
        samples.append(time.perf_counter() - start)
    return min(samples), result


def check_visibility(scene, objects, distances):
    failures = []
    legacy_misses = 0
    for frame, distance in enumerate(distances):
        pose = pose_at(distance)
        near, far, scene_near, scene_far, floor, dist, limited = \
            compute_clip_values(pose.position, scene)
        clip = ClipPlanes(
            near=near, far=far, distance=dist, radius=scene.radius,
            scene_near=scene_near, scene_far=scene_far,
            near_floor=floor, near_limited=limited)
        report = audit_visibility(objects, pose, FOV, FOV, clip,
                                  frame=frame)
        if report.missing_count:
            failures.append((distance, report.missing[:5]))

        legacy_near, legacy_far, _sn, _sf, _nf, _d, _lim = \
            legacy_clip_values(pose.position, scene)
        legacy_clip = ClipPlanes(near=legacy_near, far=legacy_far,
                                 near_floor=legacy_near)
        legacy_report = audit_visibility(
            objects, pose, FOV, FOV, legacy_clip, frame=frame)
        legacy_misses += legacy_report.missing_count
    return failures, legacy_misses


def main(argv):
    frames = int(argv[1]) if len(argv) > 1 else DEFAULT_FRAMES
    max_ratio = float(argv[2]) if len(argv) > 2 else DEFAULT_MAX_RATIO
    runs = int(argv[3]) if len(argv) > 3 else DEFAULT_RUNS

    scene, objects = build_scene()
    distances = build_frames(frames)

    failures, legacy_misses = check_visibility(scene, objects, distances)
    if failures:
        print("VISIBILITY_GATE_FAILED")
        for distance, missing in failures[:10]:
            print(f"  distance={distance:g}: {missing}")
        return 1

    adaptive_times = []
    legacy_times = []
    adaptive_result = 0
    legacy_result = 0
    for _ in range(runs):
        start = time.perf_counter()
        adaptive_result = frame_workload(scene, objects, distances, True)
        adaptive_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        legacy_result = frame_workload(scene, objects, distances, False)
        legacy_times.append(time.perf_counter() - start)

    adaptive_best = min(adaptive_times)
    legacy_best = min(legacy_times)
    ratio = adaptive_best / legacy_best if legacy_best else float("inf")

    update_adaptive, _ = timed(update_workload, scene, distances, True,
                               runs=runs)
    update_legacy, _ = timed(update_workload, scene, distances, False,
                             runs=runs)
    update_ratio = update_adaptive / update_legacy if update_legacy else 0.0

    print(f"frames={frames} objects={len(objects)} runs={runs}")
    print(f"adaptive_frame_s={adaptive_best:.6f} "
          f"legacy_frame_s={legacy_best:.6f} ratio={ratio:.4f}")
    print(f"adaptive_update_s={update_adaptive:.6f} "
          f"legacy_update_s={update_legacy:.6f} ratio={update_ratio:.4f}")
    print(f"adaptive_visible={adaptive_result} legacy_visible={legacy_result}")
    print(f"legacy_missing_objects={legacy_misses}")
    print("corrected_missing_objects=0")
    print(f"max_ratio={max_ratio:.2f}")

    if ratio > max_ratio:
        print("PERFORMANCE_GATE_FAILED")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
