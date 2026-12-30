"""Command line: sweep a simulated room and write the map."""

from __future__ import annotations

import argparse
import json
import math
import sys

from . import __version__
from .grid import OccupancyGrid, to_png
from .icp import match, transform
from .odometry import Odometry
from .plan import astar, blocked_cells, path_length
from .world import Pose, Scan, corridor, room, sweep


def scene_by_name(name: str):
    if name == "room":
        return room(8.0, 6.0, door_at=5.5, pillar=True)
    if name == "corridor":
        return corridor(10.0, 2.0)
    raise SystemExit(f"unknown scene {name!r}, try room or corridor")


def path_for_scene(name: str) -> list[Pose]:
    """A short drive that is enough to see the mapping work, not a demonstration of SLAM."""
    if name == "corridor":
        return [Pose(1.5 + 0.6 * i, 1.0, 0.0) for i in range(8)]
    return [Pose(1.2 + 0.5 * i, 1.2, 0.0) for i in range(6)]


def build_grid(scene: str, resolution: float, beams: int, noise: float) -> tuple[OccupancyGrid, int]:
    """Sweep the scene from its demo path and return the map plus the number of sweeps."""
    world = scene_by_name(scene)
    poses = path_for_scene(scene)
    span_x, span_y = (10.0, 2.0) if scene == "corridor" else (8.0, 6.0)
    width = int(math.ceil(span_x / resolution)) + 1
    height = int(math.ceil(span_y / resolution)) + 1
    grid = OccupancyGrid(width=width, height=height, resolution=resolution)
    for pose in poses:
        grid.integrate(sweep(world, pose, beams=beams, noise=noise, seed=1))
    return grid, len(poses)


def parse_point(text: str) -> tuple[float, float]:
    try:
        x, y = text.split(",")
        return float(x), float(y)
    except ValueError:
        raise SystemExit(f"expected a point as x,y but got {text!r}")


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

    planner = sub.add_parser("plan", help="map the scene, then plan a route through it")
    planner.add_argument("--scene", default="room", choices=["room", "corridor"])
    planner.add_argument("--start", required=True, help="start point in metres, as x,y")
    planner.add_argument("--goal", required=True, help="goal point in metres, as x,y")
    planner.add_argument("--radius", type=float, default=0.15, help="robot radius in metres")
    planner.add_argument("--out", default="path.png", help="PNG to write")
    planner.add_argument("--resolution", type=float, default=0.05, help="metres per cell")
    planner.add_argument("--beams", type=int, default=360, help="rays per sweep")
    planner.add_argument("--scale", type=int, default=4, help="pixel repeat per cell in the PNG")
    planner.add_argument("--json", action="store_true", help="print the summary as JSON")

    slam = sub.add_parser("slam", help="map the scene while estimating the poses with ICP")
    slam.add_argument("--scene", default="room", choices=["room", "corridor"])
    slam.add_argument("--out", default="slam.png", help="PNG to write")
    slam.add_argument("--resolution", type=float, default=0.05, help="metres per cell")
    slam.add_argument("--beams", type=int, default=360, help="rays per sweep")
    slam.add_argument("--odom-noise", type=float, default=0.12,
                      help="odometry error per step, metres, 1 sigma")
    slam.add_argument("--scale", type=int, default=4, help="pixel repeat per cell in the PNG")
    slam.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument("--version", action="version", version=f"tinyslam {__version__}")
    args = parser.parse_args(argv)

    if args.resolution <= 0:
        print("resolution must be positive", file=sys.stderr)
        return 2

    if args.command == "plan":
        return run_plan(args, parser)
    if args.command == "slam":
        return run_slam(args, parser)

    grid, sweeps = build_grid(args.scene, args.resolution, args.beams, args.noise)

    with open(args.out, "wb") as fh:
        fh.write(to_png(grid, scale=args.scale))

    counts = grid.counts()
    total = grid.width * grid.height
    summary = {
        "scene": args.scene,
        "sweeps": sweeps,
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
        print(f"scene {args.scene}: {sweeps} sweeps, {args.beams} beams, {args.resolution} m/cell")
        print(f"grid {grid.width}x{grid.height} cells")
        print(f"free {summary['free_pct']}%  occupied {summary['occupied_pct']}%  unknown {summary['unknown_pct']}%")
        print(f"map written to {args.out}")
    return 0


def run_plan(args, parser) -> int:
    grid, sweeps = build_grid(args.scene, args.resolution, args.beams, 0.0)
    start = grid.to_cell(*parse_point(args.start))
    goal = grid.to_cell(*parse_point(args.goal))
    blocked = blocked_cells(grid, args.radius)
    path = astar(grid, blocked, start, goal)
    if path is None:
        print("no route: the start or the goal is blocked, or the two are not connected",
              file=sys.stderr)
        return 1
    with open(args.out, "wb") as fh:
        fh.write(to_png(grid, scale=args.scale, path=path))
    length = path_length(grid, path)
    summary = {
        "scene": args.scene,
        "sweeps": sweeps,
        "robot_radius_m": args.radius,
        "start": start,
        "goal": goal,
        "steps": len(path),
        "path_length_m": round(length, 2),
        "out": args.out,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"scene {args.scene}, robot radius {args.radius} m")
        print(f"route from {args.start} to {args.goal}: {len(path)} cells, {length:.2f} m")
        print(f"map with the route drawn written to {args.out}")
    return 0


def run_slam(args, parser) -> int:
    """Map while estimating poses: odometry proposes, ICP corrects, ground truth keeps us honest."""
    world = scene_by_name(args.scene)
    poses = path_for_scene(args.scene)
    span_x, span_y = (10.0, 2.0) if args.scene == "corridor" else (8.0, 6.0)
    grid = OccupancyGrid(width=int(math.ceil(span_x / args.resolution)) + 1,
                         height=int(math.ceil(span_y / args.resolution)) + 1,
                         resolution=args.resolution)

    odom = Odometry(step_forward=poses[1].x - poses[0].x, sigma_forward=args.odom_noise, seed=7)
    estimate = poses[0]
    map_points: list[tuple[float, float]] = []
    rows = []
    for index, truth in enumerate(poses):
        scan = sweep(world, truth, beams=args.beams, seed=1)
        points = scan.local_points()
        if index:
            prior = odom.next_pose(estimate)
            before = math.hypot(prior.x - truth.x, prior.y - truth.y)
            result = match(points, map_points, initial=prior)
            estimate = result.pose
            after = math.hypot(estimate.x - truth.x, estimate.y - truth.y)
            rows.append({"sweep": index, "odom_error_m": round(before, 3),
                         "icp_error_m": round(after, 3), "iterations": result.iterations,
                         "converged": result.converged, "rms": round(result.rms_error, 4)})
        grid.integrate(Scan(estimate, scan.angles, scan.ranges, scan.max_range))
        map_points.extend(transform(points, estimate)[::2])  # every other point keeps it quick

    with open(args.out, "wb") as fh:
        fh.write(to_png(grid, scale=args.scale))

    odom_mean = sum(r["odom_error_m"] for r in rows) / len(rows)
    icp_mean = sum(r["icp_error_m"] for r in rows) / len(rows)
    summary = {
        "scene": args.scene,
        "sweeps": len(poses),
        "odom_mean_error_m": round(odom_mean, 3),
        "icp_mean_error_m": round(icp_mean, 3),
        "icp_worst_error_m": round(max(r["icp_error_m"] for r in rows), 3),
        "all_converged": all(r["converged"] for r in rows),
        "out": args.out,
        "per_sweep": rows,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"scene {args.scene}: {len(poses)} sweeps, {args.beams} beams")
        for row in rows:
            print(f"  sweep {row['sweep']}: odometry off by {row['odom_error_m']:.3f} m, "
                  f"after ICP {row['icp_error_m']:.3f} m "
                  f"({row['iterations']} iterations, rms {row['rms']:.3f})")
        print(f"mean error: odometry {odom_mean:.3f} m, with ICP {icp_mean:.3f} m")
        print(f"map written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
