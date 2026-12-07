# Camera collision / wall-clip avoidance

Demonstrates `direct.showutil.CameraCollision.CameraCollisionSystem`, a
third-person camera rig that never ends up inside collision geometry.

## What it shows

- a **ray probe** from the orbit target along the view axis for line of
  sight,
- a **sphere probe** with the camera's clearance radius that catches thin
  and angled geometry the ray grazes,
- **distance shrink** against every blocking body plus a small surface
  `skin` so the camera never rests exactly on a wall,
- **smoothed pull-out** (exponential ease) while pull-in is instantaneous,
  guaranteeing no frame ends inside geometry,
- a live **camera / target distance / hit body / actual distance** table
  (`CameraCollisionSystem.table`, updated every frame) and a
  **penetration-event log** (`CameraCollisionSystem.log`, also broadcast as
  the `camera-penetration` and `camera-clear` messenger events).

## Controls

- hold the left mouse button and move the mouse to orbit,
- mouse wheel or `W` / `S` to change the requested camera distance,
- `T` toggles the per-frame table overlay.

## Running

```sh
python main.py
```

The arena contains four enclosing walls and two overlapping pillars, so
orbiting into any corner exercises the flush-surface, overlapping-body and
fast-rotation boundary cases.

## Tests and performance gate

- `tests/showutil/test_camera_collision_math.py` - unit tests for the
  Panda3D-free math core (also runnable with `python -m unittest`),
- `tests/showutil/test_camera_collision_boundaries.py` - the four required
  boundary cases driven as full frame sequences,
- `tests/showutil/test_camera_collision_system.py` - Panda3D integration
  tests (skipped automatically without a Panda3D build),
- `tests/showutil/bench_camera_collision.py` - 1000-frame performance gate;
  the representative 8-body scene must stay below 2 ms of detection work.
