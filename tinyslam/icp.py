"""Scan matching: estimate the pose change between two sweeps of the same room.

ICP (iterative closest point), the plain version: match every point of the new scan to its
nearest neighbour in the reference scan, solve for the rigid transform that best explains those
pairs, apply it, repeat until the transform stops moving.

It needs a decent starting guess, which is why a robot brings odometry and why the CLI feeds
odometry in as the prior. ICP alone, from a guess half a metre out, will happily converge onto
the wrong wall and report a small residual while doing it. The README says so, and one of the
tests exists to keep that honest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .world import Pose

Point = tuple[float, float]


def transform(points: list[Point], pose: Pose) -> list[Point]:
    cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
    return [(pose.x + cos_t * x - sin_t * y, pose.y + sin_t * x + cos_t * y) for x, y in points]


def compose(outer: Pose, inner: Pose) -> Pose:
    """Apply `inner` first, then `outer`, in the same frame."""
    cos_t, sin_t = math.cos(outer.theta), math.sin(outer.theta)
    return Pose(outer.x + cos_t * inner.x - sin_t * inner.y,
                outer.y + sin_t * inner.x + cos_t * inner.y,
                outer.theta + inner.theta)


def best_fit_transform(source: list[Point], target: list[Point]) -> Pose:
    """The rigid transform that best maps source onto target, for paired points.

    In 2D this has a closed form: the rotation that maximises the correlation between the two
    centred point sets is atan2 of the summed cross and dot products, no SVD needed. That is
    the whole reason 2D scan matching is cheap enough to do in a scan loop.
    """
    if len(source) != len(target):
        raise ValueError("best_fit_transform needs paired points of equal length")
    n = len(source)
    if n == 0:
        raise ValueError("no points to fit")
    sx = sum(p[0] for p in source) / n
    sy = sum(p[1] for p in source) / n
    tx = sum(p[0] for p in target) / n
    ty = sum(p[1] for p in target) / n

    dot = cross = 0.0
    for (x, y), (u, v) in zip(source, target):
        ax, ay = x - sx, y - sy
        bx, by = u - tx, v - ty
        dot += ax * bx + ay * by
        cross += ax * by - ay * bx
    theta = math.atan2(cross, dot)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return Pose(tx - (cos_t * sx - sin_t * sy), ty - (sin_t * sx + cos_t * sy), theta)


def nearest(reference: list[Point], point: Point) -> tuple[Point, float]:
    best = reference[0]
    best_d = float("inf")
    px, py = point
    for rx, ry in reference:
        d = (rx - px) ** 2 + (ry - py) ** 2
        if d < best_d:
            best_d = d
            best = (rx, ry)
    return best, math.sqrt(best_d)


@dataclass
class Match:
    pose: Pose
    iterations: int
    rms_error: float
    converged: bool
    pairs: int


def match(
    source: list[Point],
    reference: list[Point],
    initial: Pose | None = None,
    max_iterations: int = 40,
    tolerance: float = 1e-4,
    max_correspondence: float = 0.6,
) -> Match:
    """Align `source` onto `reference`, starting from `initial`.

    Points further than `max_correspondence` from anything in the reference are dropped rather
    than matched to the nearest thing anyway, because a beam that saw through a doorway in one
    sweep and hit a wall in the next would otherwise drag the solution towards itself.
    """
    if not source or not reference:
        raise ValueError("both scans need points")
    pose = initial or Pose(0.0, 0.0, 0.0)
    rms = float("inf")
    pairs = 0
    for iteration in range(1, max_iterations + 1):
        world = transform(source, pose)
        matched_source: list[Point] = []
        matched_target: list[Point] = []
        total = 0.0
        for point in world:
            target, distance = nearest(reference, point)
            if distance <= max_correspondence:
                matched_source.append(point)
                matched_target.append(target)
                total += distance * distance
        pairs = len(matched_source)
        if pairs < 3:
            return Match(pose, iteration, float("inf"), False, pairs)
        rms = math.sqrt(total / pairs)
        delta = best_fit_transform(matched_source, matched_target)
        pose = compose(delta, pose)
        if abs(delta.x) < tolerance and abs(delta.y) < tolerance and abs(delta.theta) < tolerance:
            return Match(pose, iteration, rms, True, pairs)
    return Match(pose, max_iterations, rms, False, pairs)
