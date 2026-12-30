# tiny-slam

Map a room with a 2D lidar, then plan a route through it. No ROS, no GPU, no dependencies
outside the Python standard library.

![A mapped room](docs/room-map.png)

That is a 8 x 6 m room with a doorway, mapped from six simulated lidar sweeps at 5 cm per
cell. White is free space, black is an obstacle, grey is a cell no beam reached.

**Status, honestly:** the poses now come from the data, but only because odometry proposes them
and ICP corrects them. There is no loop closure and no global optimisation, so this is scan
matching, not a full SLAM system: drift is corrected locally and never eliminated.

## Why this exists

Two reasons. I build small robots and ESP32 sensor rigs, and I wanted a way to test mapping
and planning code on my laptop before any hardware is on the bench. And an occupancy grid is
the one data structure every mobile-robot job asks about, so it is worth having one I can
explain line by line rather than one I imported.

## Running it

```bash
git clone https://github.com/ZaRedBlade/tiny-slam
cd tiny-slam
python3 -m tinyslam map --scene room --out room.png
```

```
scene room: 6 sweeps, 360 beams, 0.05 m/cell
grid 161x121 cells
free 96.96%  occupied 2.14%  unknown 0.9%
map written to room.png
```

Options: `--scene room|corridor`, `--resolution` (metres per cell, default 0.05), `--beams`
per sweep, `--noise` (range noise sigma in metres, default 0), `--scale` (pixel repeat in the
PNG), `--json` for a machine-readable summary.

Plan a route through the map it just built:

```bash
python3 -m tinyslam plan --scene room --start 1.2,1.2 --goal 6.5,5.0 --radius 0.15 --out route.png
```

```
scene room, robot radius 0.15 m
route from 1.2,1.2 to 6.5,5.0: 108 cells, 6.94 m
map with the route drawn written to route.png
```

![A planned route through the mapped room](docs/room-route.png)

Map it while estimating the poses, with odometry as the prior and ICP as the correction:

```bash
python3 -m tinyslam slam --scene room --odom-noise 0.12 --out slam.png
```

```
scene room: 6 sweeps, 360 beams
  sweep 1: odometry off by 0.031 m, after ICP 0.005 m (12 iterations, rms 0.068)
  sweep 3: odometry off by 0.122 m, after ICP 0.021 m (19 iterations, rms 0.049)
  sweep 5: odometry off by 0.207 m, after ICP 0.026 m (16 iterations, rms 0.053)
mean error: odometry 0.084 m, with ICP 0.016 m
```

That is the honest way to show a matcher working: the simulation knows the true pose, so the
error is measured, not asserted.

## How the mapping works

Each cell stores **log-odds**, not a probability. A beam that ends in a cell adds `+0.85`
there and subtracts `0.40` from every cell it crossed on the way. Adding is what makes this
work: evidence accumulates, a single grazing beam cannot declare a cell free, and the cell
never saturates the way a naive `p = p * 0.7` update does. A cell is reported occupied above
0.65 and free below 0.35, and anything between is unknown.

Beams are traced with the **Amanatides-Woo voxel traversal**, not a line rasteriser. It steps
to whichever cell boundary the ray reaches first, so it visits every cell the ray actually
crosses. A Bresenham line skips cells that a ray clips at the corner, which shows up as
one-cell gaps in a wall; that is why the first version of this left grey holes in the map.

The world is made of straight wall segments, and a beam's range is the nearest intersection
with any of them. The scan is a `Pose` plus a tuple of beam angles and ranges, so a real
sensor's sweep can replace the simulated one without touching the mapper.

## How the planning works

The robot is not a point, so before searching, every occupied cell blocks a disc of the robot
radius around itself. That is a cheap configuration-space expansion: exact for a circular
robot, and it narrows every doorway by exactly the robot's width, which is the honest cost of
having a body. With `--radius 0` you get the raw map back.

A* then runs on the 8-connected grid with unit cost for a step and sqrt(2) for a diagonal, and
the octile distance as the heuristic, which is admissible for those costs, so the first time
the goal leaves the queue the path is optimal. A diagonal step is refused when both cells
beside it are blocked: without that rule the planner happily cuts a corner through a wall
corner that the robot cannot fit through, which is the classic way to get a path that looks
fine on screen and fails on the floor.

## How the poses are estimated

Wheel odometry integrates motion and accumulates error without bound, so it makes a good guess
and a bad estimate. ICP takes that guess and aligns the new sweep to the map built so far:
match every point to its nearest neighbour, solve the rigid transform that best explains those
pairs, apply it, repeat until the transform stops moving. In 2D the transform has a closed
form (atan2 of the summed cross and dot products), which is why this is cheap enough to run
every sweep.

Two things about it are worth knowing, and both are in the code as limits rather than
footnotes:

- **It needs a prior.** From a guess half a metre out, ICP converges onto the wrong wall and
  reports a small residual while doing it. Odometry is not a convenience here, it is what
  keeps the matcher in the right basin.
- **A plain rectangle is a degenerate world to align scans in.** Sliding along a flat wall
  costs almost nothing, so the matcher has no reason to prefer the true translation. The room
  scene has an interior pillar for exactly this reason, and the first version of this command,
  without the pillar, made the estimate worse than the odometry it started from.

## What is simplified, and why

- **The world is 2D.** Walls are infinitely thin line segments. Real walls have thickness,
  glass, and a floor that a 2D scan at knee height sees as an obstacle. Good enough to test
  mapping, not enough to claim a real floor plan.
- **The lidar is a point with no beam width and no divergence.** A real beam is a cone, and a
  cone returns the nearest surface inside it, which is why real maps show walls slightly
  thicker than they are. `--noise` adds range noise but nothing else: no dropouts, no
  mixed pixels at edges, no reflectance dependence.
- **Poses are estimated, but only locally.** Odometry plus ICP corrects drift between
  consecutive sweeps. Nothing closes a loop, nothing optimises the trajectory as a whole, and
  the map is not used to re-localise. Drive a circuit and the end will not meet the start.
- **The planner ignores the robot's heading.** It is a holonomic path, not a drivable
  trajectory: no turning radius, no acceleration limit, no time dimension. Something like a
  differential-drive robot needs the path smoothed and then followed by a controller.
- **No loop closure and no map maintenance.** Cells never decay, so a moved chair stays an
  obstacle forever in the map.

## Tests

```bash
python3 -m unittest discover -v
```

70 tests, all hermetic: ray-segment intersection geometry, the voxel traversal, log-odds
arithmetic and its clamping, classification thresholds, a single beam marking exactly the
cells it should, evidence accumulating over repeated sweeps, the PNG encoder's header and
pixel values, obstacle inflation, A* on an empty grid, around a wall and through a single gap,
no route through a sealed wall, no corner cutting, path length in metres, the rigid-transform
closed form on translations and rotations, ICP recovering a known offset from a good prior,
ICP refusing to converge on scans with nothing in common, and odometry's nominal step and
seeded noise.

## Next

1. Real data: a CSV of `angle,range` rows from an ESP32 or an RPLIDAR sweep.
2. Loop closure, which is what turns scan matching into mapping that stays consistent.
3. Replanning as the map changes, which is what makes it useful on a moving robot.

MIT licensed.
