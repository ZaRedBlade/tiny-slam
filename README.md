# tiny-slam

Map a room with a 2D lidar, then plan a route through it. No ROS, no GPU, no dependencies
outside the Python standard library.

![A mapped room](docs/room-map.png)

That is a 8 x 6 m room with a doorway, mapped from six simulated lidar sweeps at 5 cm per
cell. White is free space, black is an obstacle, grey is a cell no beam reached.

**Status, honestly:** today this is occupancy mapping with the poses handed to it. Scan
matching that estimates the poses from the scans themselves is the next commit, and until
that lands the "S" in the name is a plan rather than a claim.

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

## What is simplified, and why

- **The world is 2D.** Walls are infinitely thin line segments. Real walls have thickness,
  glass, and a floor that a 2D scan at knee height sees as an obstacle. Good enough to test
  mapping, not enough to claim a real floor plan.
- **The lidar is a point with no beam width and no divergence.** A real beam is a cone, and a
  cone returns the nearest surface inside it, which is why real maps show walls slightly
  thicker than they are. `--noise` adds range noise but nothing else: no dropouts, no
  mixed pixels at edges, no reflectance dependence.
- **Poses are given, not estimated.** The demo drives a straight line of poses. That is dead
  reckoning with zero error, which is not what a robot has.
- **No loop closure and no map maintenance.** Cells never decay, so a moved chair stays an
  obstacle forever in the map.

## Tests

```bash
python3 -m unittest discover -v
```

45 tests, all hermetic: ray-segment intersection geometry, the voxel traversal, log-odds
arithmetic and its clamping, classification thresholds, a single beam marking exactly the
cells it should, evidence accumulating over repeated sweeps, and the PNG encoder's header and
pixel values.

## Next

1. A* on the inflated grid, with the route drawn into the map.
2. Odometry plus ICP scan matching, so the poses come from the scans.
3. Real data: a CSV of `angle,range` rows from an ESP32 or an RPLIDAR sweep.

MIT licensed.
