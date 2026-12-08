import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "direct" / "src"))

from showutil.CameraZoomMath import (  # noqa: E402
    ClipFrustum,
    ClipPlanes,
    CameraPose,
    SceneObject,
    Sphere,
    ZoomClipController,
    audit_visibility,
    build_zoom_sweep,
    compute_clip_planes,
    compute_clip_values,
    legacy_adjust_clip_values,
    legacy_center_trackball_clip_values,
    legacy_clip_values,
)


def make_scene_objects(radius=10.0, count=240, seed=7, object_radius=0.15):
    rng = random.Random(seed)
    objects = []
    for index in range(count):
        # Distribute in a sphere, with some objects deliberately on the
        # boundary so the far-plane margin is exercised.
        if index % 8 == 0:
            direction = (rng.uniform(-1, 1), rng.uniform(-1, 1),
                         rng.uniform(-1, 1))
            length = math.sqrt(sum(v * v for v in direction)) or 1.0
            center = tuple(radius * v / length for v in direction)
        else:
            center = (rng.uniform(-radius, radius),
                      rng.uniform(-radius, radius),
                      rng.uniform(-radius, radius))
        objects.append(SceneObject(f"object-{index}", center,
                                   object_radius))
    return objects


def pose_at(distance, target=(0.0, 0.0, 0.0)):
    return CameraPose(
        (target[0] - distance, target[1], target[2]),
        (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def test_far_plane_always_covers_scene_on_zoom_out():
    scene = Sphere((0.0, 0.0, 0.0), 10.0)
    for distance in (0.0, 1.0, 10.0, 100.0, 1000.0, 1e5, 1e9):
        pose = pose_at(distance)
        clip = compute_clip_planes(pose, scene, 90.0, 90.0)
        assert clip.valid
        assert clip.far >= scene.radius + distance - 1e-6
        assert clip.near > 0.0


def test_zero_missing_on_full_zoom_sweep():
    scene = Sphere((0.0, 0.0, 0.0), 10.0)
    objects = make_scene_objects()
    sweep = (0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0, 11.0,
             20.0, 100.0, 1000.0, 1e4, 1e6, 1e9)
    for frame, distance in enumerate(sweep):
        pose = pose_at(distance)
        clip = compute_clip_planes(pose, scene, 90.0, 90.0)
        report = audit_visibility(objects, pose, 90.0, 90.0, clip,
                                  frame=frame)
        assert report.missing_count == 0, report.missing
        assert report.visible_count == report.expected_count


def test_legacy_fixed_far_plane_reproduces_missing_objects():
    scene = Sphere((0.0, 0.0, 0.0), 10.0)
    objects = make_scene_objects()
    pose = pose_at(1e5)
    near, far, scene_near, scene_far, floor, distance, limited = \
        legacy_clip_values(pose.position, scene)
    legacy_clip = ClipPlanes(near=near, far=far, distance=distance,
                             radius=scene.radius, scene_near=scene_near,
                             scene_far=scene_far, near_floor=floor,
                             near_limited=limited)
    report = audit_visibility(objects, pose, 90.0, 90.0, legacy_clip)
    assert report.missing_count > 0
    assert all(miss.reason == "far" for miss in report.missing)


def test_adaptive_planes_keep_extreme_far_near_ratio_bounded():
    for radius in (1e-4, 1.0, 10.0, 1e6):
        scene = Sphere((0.0, 0.0, 0.0), radius)
        # Covers camera-inside-scene, camera-on-surface, and extreme dolly
        # out ratios.
        for distance in (0.0, radius * 0.01, radius * 0.5, radius * 0.99,
                         radius, radius * 1.01, radius * 2.0, radius * 1e5,
                         radius * 1e9):
            pose = pose_at(distance)
            clip = compute_clip_planes(pose, scene, 90.0, 90.0)
            assert clip.valid
            assert clip.near > 0.0
            assert clip.far > clip.near
            assert clip.ratio <= clip.max_depth_ratio * (1.0 + 1e-9)
            assert clip.depth_safe
            # A 24-bit depth buffer must not collapse the far plane.
            assert math.isfinite(clip.depth_resolution_at(clip.far, 24))


def test_wide_fov_legacy_center_trackball_can_produce_negative_near():
    # WindowFramework::center_trackball() uses radius / tan(fov/2).  For a
    # wide FOV that distance is smaller than the radius, so the old near
    # calculation becomes negative.
    near, far = legacy_center_trackball_clip_values(0.0, 10.0, 170.0)
    assert near < 0.0
    assert far >= 1000.0
    adaptive = compute_clip_planes(pose_at(0.0), Sphere((0, 0, 0), 10.0),
                                   170.0, 170.0)
    assert adaptive.near > 0.0
    assert adaptive.valid


def test_adaptive_depth_precision_beats_legacy_outside_scene():
    scene = Sphere((0.0, 0.0, 0.0), 10.0)
    pose = pose_at(1000.0)
    adaptive = compute_clip_planes(pose, scene, 90.0, 90.0)
    legacy = ClipPlanes(0.1, 1000.0)
    legacy_res = legacy.depth_resolution_at(1000.0, 24)
    adaptive_res = adaptive.depth_resolution_at(1000.0, 24)
    assert adaptive_res < legacy_res * 1e-2


def test_visibility_report_classifies_near_far_and_side_clipping():
    pose = pose_at(0.0)
    clip = ClipPlanes(near=1.0, far=3.0)
    objects = [
        SceneObject("visible", (2.0, 0.0, 0.0), 0.1),
        SceneObject("too-near", (0.25, 0.0, 0.0), 0.1),
        SceneObject("too-far", (10.0, 0.0, 0.0), 0.1),
        SceneObject("outside-side", (2.0, 5.0, 0.0), 0.1),
        SceneObject("behind", (-2.0, 0.0, 0.0), 0.1),
    ]
    report = audit_visibility(objects, pose, 90.0, 90.0, clip,
                              expected_near=1.0)
    assert [miss.object_id for miss in report.missing] == ["too-far"]
    assert report.missing[0].reason == "far"
    assert report.visible_count == 1


def test_near_plane_does_not_drop_scene_objects_at_max_zoom_in():
    scene = Sphere((0.0, 0.0, 0.0), 10.0)
    objects = make_scene_objects()
    # Camera is just outside the scene; all objects still ahead of the
    # camera should survive the near-plane fit.
    pose = pose_at(10.01)
    clip = compute_clip_planes(pose, scene, 90.0, 90.0)
    report = audit_visibility(objects, pose, 90.0, 90.0, clip)
    assert report.missing_count == 0
    assert clip.near <= 0.011 + 1e-9


def test_clip_controller_recomputes_only_when_pose_changes():
    scene = Sphere((0.0, 0.0, 0.0), 10.0)
    controller = ZoomClipController(scene)
    pose = pose_at(10.0)
    first = controller.update(pose, 90.0, 90.0)
    assert controller.update_count == 1
    second = controller.update(pose, 90.0, 90.0)
    assert controller.update_count == 1
    assert first == second
    controller.update(pose_at(100.0), 90.0, 90.0)
    assert controller.update_count == 2


def test_camera_basis_and_frustum_orientation():
    pose = CameraPose((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                      (0.0, 0.0, 1.0))
    right, up, forward = pose.basis()
    assert forward == (1.0, 0.0, 0.0)
    assert up == (0.0, 0.0, 1.0)
    assert right == (0.0, -1.0, 0.0)
    frustum = ClipFrustum(pose, 90.0, 90.0, 1.0, 10.0)
    assert frustum.contains_point((5.0, 0.0, 0.0))
    assert not frustum.contains_point((-5.0, 0.0, 0.0))
    assert not frustum.contains_point((20.0, 0.0, 0.0))
    assert frustum.intersects_sphere((5.0, 4.9, 0.0), 0.2)
    assert frustum.sphere_relation((5.0, 5.5, 0.0), 0.1) == 0


def test_build_zoom_sweep_places_camera_behind_target():
    poses = build_zoom_sweep([1.0, 10.0])
    assert poses[0].position == (-1.0, 0.0, 0.0)
    assert poses[1].position == (-10.0, 0.0, 0.0)
    assert poses[0].forward == (1.0, 0.0, 0.0)
