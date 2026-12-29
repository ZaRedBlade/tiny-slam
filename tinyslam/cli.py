"""Command line: sweep a simulated room and write the map."""

from __future__ import annotations

import argparse
import json
import math
import sys

from . import __version__
from .grid import OccupancyGrid, to_png
from .world import Pose, corridor, room, sweep


def scene_by_name(name: str):
    if name == "room":
        return room(8.0, 6.0, door_at=5.5)
    if name == "corridor":
        return corridor(10.0, 2.0)
    raise SystemExit(f"unknown scene {name!r}, try room or corridor")


def path_for_scene(name: str) -> list[Pose]:
    """A short drive that is enough to see the mapping work, not a demonstration of SLAM."""
    if name == "corridor":
        return [Pose(1.5 + 0.6 * i, 1.0, 0.0) for i in range(8)]
    return [Pose(1.2 + 0.5 * i, 1.2, 0.0) for i in range(6)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tinyslam",
        description="Map a simulated 2D room with an occupancy grid.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    mapper = sub.add_parser("map", help="sweep a scene and write the occupancy map")
    mapper.add_argument("--scene", default="room", choices=["room", "corridor"])
    mapper.add_argument("--out", default="map.png", help="PNG to write")
    mapper.add_argument("--resolution", type=float, default=0.05, help="metres per cell")
    mapper.add_argument("--beams", type=int, default=360, help="rays per sweep")
    mapper.add_argument("--noise", type=float, default=0.0, help="range noise sigma, metres")
    mapper.add_argument("--scale", type=int, default=4, help="pixel repeat per cell in the PNG")
    mapper.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument("--version", action="version", version=f"tinyslam {__version__}")
    args = parser.parse_args(argv)

    if args.command != "map":
        parser.error("nothing to do")

    if args.resolution <= 0:
        print("resolution must be positive", file=sys.stderr)
        return 2

    world = scene_by_name(args.scene)
    poses = path_for_scene(args.scene)

    span_x, span_y = (10.0, 2.0) if args.scene == "corridor" else (8.0, 6.0)
    width = int(math.ceil(span_x / args.resolution)) + 1
    height = int(math.ceil(span_y / args.resolution)) + 1
    grid = OccupancyGrid(width=width, height=height, resolution=args.resolution)

    for pose in poses:
        grid.integrate(sweep(world, pose, beams=args.beams, noise=args.noise, seed=1))

    with open(args.out, "wb") as fh:
        fh.write(to_png(grid, scale=args.scale))

    counts = grid.counts()
    total = grid.width * grid.height
    summary = {
        "scene": args.scene,
        "sweeps": len(poses),
        "beams_per_sweep": args.beams,
        "resolution_m": args.resolution,
        "png_pixels": [grid.width * args.scale, grid.height * args.scale],
        "grid": [grid.width, grid.height],
        "out": args.out,
        "counts": counts,
        "occupied_pct": round(100.0 * counts["occupied"] / total, 2),
        "free_pct": round(100.0 * counts["free"] / total, 2),
        "unknown_pct": round(100.0 * counts["unknown"] / total, 2),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"scene {args.scene}: {len(poses)} sweeps, {args.beams} beams, {args.resolution} m/cell")
        print(f"grid {grid.width}x{grid.height} cells")
        print(f"free {summary['free_pct']}%  occupied {summary['occupied_pct']}%  unknown {summary['unknown_pct']}%")
        print(f"map written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
