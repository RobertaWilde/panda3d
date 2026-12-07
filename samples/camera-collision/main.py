#!/usr/bin/env python

""" Third-person camera collision / wall-clip avoidance demo.

Orbit a camera around a target inside a small arena with walls and pillars.
The CameraCollisionSystem casts a ray plus a camera-sized sphere every
frame, shrinks the camera-target distance on contact, eases back when the
obstruction clears, and keeps a live
"camera / target distance / hit body / actual distance" table plus a
penetration-event log on screen.

Controls:

* mouse / held left button  - orbit the camera
* wheel or W/S               - zoom (requested distance)
* T                          - toggle the debug table overlay
"""

from math import sin, cos

from direct.showbase.ShowBase import ShowBase
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import (
    BitMask32,
    CollisionNode,
    CollisionSphere,
    TextNode,
)

from direct.showutil.CameraCollision import (
    EVENT_PENETRATION,
    CameraCollisionSystem,
)

CAMERA_COLLIDE_MASK = BitMask32.bit(0)


class CameraCollisionDemo(ShowBase):
    def __init__(self):
        super().__init__()
        self.disable_mouse()
        self.set_background_color(0.08, 0.09, 0.12, 1.0)

        self.yaw = 0.0
        self.pitch = -0.35
        self.dragging = False

        self._build_lights()
        self._build_arena()
        self._build_target()
        self._build_camera_system()
        self._build_hud()
        self._bind_input()

        self.task_mgr.add(self.orbit_camera, "orbit-camera")

    # ------------------------------------------------------------- scene setup

    def _build_lights(self):
        from panda3d.core import AmbientLight, DirectionalLight

        ambient = self.render.attach_new_node(AmbientLight("ambient"))
        ambient.node().set_color((0.45, 0.45, 0.5, 1.0))
        self.render.set_light(ambient)

        sun = self.render.attach_new_node(DirectionalLight("sun"))
        sun.node().set_color((0.9, 0.9, 0.85, 1.0))
        sun.set_hpr(30.0, -45.0, 0.0)
        self.render.set_light(sun)

    def _add_wall(self, name, position, radius, color):
        # Visible flat marker facing the orbit target.
        from panda3d.core import CardMaker
        card = CardMaker(name + "-card")
        card.set_frame(-radius, radius, -radius, radius)
        visual = self.render.attach_new_node(card.generate())
        visual.set_pos(*position)
        visual.look_at(self.camera_target)
        visual.set_color(*color, 1.0)

        # Invisible solid used by the collision probes.
        cn = CollisionNode(name)
        cn.add_solid(CollisionSphere((0, 0, 0), radius))
        cn.set_into_collide_mask(CAMERA_COLLIDE_MASK)
        wall = self.render.attach_new_node(cn)
        wall.set_pos(*position)
        return wall

    def _build_arena(self):
        # Four walls enclosing the orbit area plus two overlapping pillars,
        # which together cover every boundary case in the test suite.
        self._add_wall("north-wall", (0, 14, 0), 2.0, (0.8, 0.3, 0.3))
        self._add_wall("south-wall", (0, -14, 0), 2.0, (0.3, 0.5, 0.8))
        self._add_wall("east-wall", (14, 0, 0), 2.0, (0.3, 0.7, 0.4))
        self._add_wall("west-wall", (-14, 0, 0), 2.0, (0.7, 0.6, 0.3))
        self._add_wall("pillar-a", (2.5, 4.0, 0), 1.0, (0.75, 0.5, 0.8))
        self._add_wall("pillar-b", (3.1, 4.4, 0), 1.0, (0.8, 0.7, 0.4))

    def _build_target(self):
        self.camera_target = self.render.attach_new_node("orbit-target")
        marker = self.loader.load_model("box")
        marker.reparent_to(self.camera_target)
        marker.set_scale(0.4)
        marker.set_color(1.0, 0.85, 0.3, 1.0)

    def _build_camera_system(self):
        self.camera_rig = CameraCollisionSystem(
            self.camera, self.camera_target, root=self.render,
            camera_radius=0.4, min_distance=1.0, skin=0.08,
            pull_out_time=0.15,
            collide_mask=CAMERA_COLLIDE_MASK,
            messenger=self.messenger)
        self.camera_rig.requested_distance = 9.0
        self.camera_rig.activate(self.task_mgr)

        self.accept(EVENT_PENETRATION, self._on_penetration)
        self.episode_count = 0

    def _build_hud(self):
        self.title = OnscreenText(
            text="Camera collision demo - drag to orbit, wheel to zoom, "
                 "T toggles the table",
            parent=self.a2d_top_center, scale=0.05, pos=(0, -0.06),
            fg=(1, 1, 1, 1), align=TextNode.A_center)
        self.table_text = OnscreenText(
            text="", parent=self.a2d_bottom_left, scale=0.04,
            pos=(-1.3, 0.92), fg=(0.8, 1.0, 0.8, 1.0),
            align=TextNode.A_left)
        self.status_text = OnscreenText(
            text="", parent=self.a2d_top_left, scale=0.045,
            pos=(-1.3, -0.12), fg=(1, 0.9, 0.6, 1),
            align=TextNode.A_left)

    # ------------------------------------------------------------------ input

    def _bind_input(self):
        self.accept("mouse1", self._start_drag)
        self.accept("mouse1-up", self._stop_drag)
        self.mouse_watcher = self.mouseWatcherNode

        self.accept("wheel_up", self._zoom, extraArgs=[-0.5])
        self.accept("wheel_down", self._zoom, extraArgs=[0.5])
        self.accept("w", self._zoom, extraArgs=[-0.5])
        self.accept("s", self._zoom, extraArgs=[0.5])
        self.accept("t", self._toggle_table)
        self.table_visible = True

    def _start_drag(self):
        self.dragging = True

    def _stop_drag(self):
        self.dragging = False

    def _zoom(self, delta):
        self.camera_rig.requested_distance = min(
            16.0, max(1.5, self.camera_rig.requested_distance + delta))

    def _toggle_table(self):
        self.table_visible = not self.table_visible

    # ------------------------------------------------------------------ frames

    def orbit_camera(self, task):
        if self.dragging and self.mouse_watcher.has_mouse():
            mx = self.mouse_watcher.get_mouse_x()
            my = self.mouse_watcher.get_mouse_y()
            if hasattr(self, "_last_mouse"):
                self.yaw -= (mx - self._last_mouse[0]) * 2.5
                self.pitch = max(
                    -1.2, min(0.2,
                              self.pitch - (my - self._last_mouse[1]) * 1.5))
            self._last_mouse = (mx, my)
        elif not self.dragging:
            self._last_mouse = (
                self.mouse_watcher.get_mouse_x(),
                self.mouse_watcher.get_mouse_y()) \
                if self.mouse_watcher.has_mouse() else (0.0, 0.0)

        # Orbit orientation; CameraCollisionSystem handles the radial
        # position and all wall avoidance.
        cp = cos(self.pitch)
        self.camera.set_hpr((0, 0, 0))
        self.camera.set_pos(
            self.camera_rig.requested_distance * cp * sin(self.yaw),
            self.camera_rig.requested_distance * cp * cos(self.yaw),
            -self.camera_rig.requested_distance * sin(self.pitch))
        self.camera.look_at(self.camera_target)

        self._refresh_hud()
        return task.cont

    def _refresh_hud(self):
        rig = self.camera_rig
        row = rig.table.latest
        if row is not None:
            self.status_text.setText(
                f"requested: {row.requested_distance:5.2f}   "
                f"actual: {row.actual_distance:5.2f}   "
                f"hit: {row.hit_body or '-'}   "
                f"episodes: {self.episode_count}")
        if self.table_visible:
            self.table_text.setText(rig.table.format_text(max_rows=10))
        else:
            self.table_text.setText("")

    def _on_penetration(self, event, duration):
        self.episode_count += 1
        print(f"[penetration] body={event.body} "
              f"frames={event.frames} duration={duration:.3f}s "
              f"min_distance={event.min_allowed_distance:.2f}")


if __name__ == "__main__":
    demo = CameraCollisionDemo()
    demo.run()
