"""The world the simulated lidar looks at, and the scan it produces.

This is a 2D world made of straight wall segments. The lidar is a point that fires rays,
with no beam width, no beam divergence and no noise unless you ask for it. Those are the
simplifications the README names: they are enough to test mapping and planning, and not
enough to claim the result would survive a real sensor without tuning.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    theta: float = 0.0  # radians, counter-clockwise from +x

    def moved(self, forward: float = 0.0, left: float = 0.0, turn: float = 0.0) -> "Pose":
        """A new pose in this pose's own frame: forward along heading, left perpendicular."""
        cos_t, sin_t = math.cos(self.theta), math.sin(self.theta)
        return Pose(
            self.x + forward * cos_t - left * sin_t,
            self.y + forward * sin_t + left * cos_t,
            self.theta + turn,
        )


@dataclass(frozen=True)
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float

    def ray_distance(self, origin: Pose, angle: float) -> float | None:
        """Distance along the ray to this segment, or None if the ray misses it."""
        dx, dy = math.cos(angle), math.sin(angle)
        ex, ey = self.x2 - self.x1, self.y2 - self.y1
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-12:
            return None  # parallel
        ox, oy = self.x1 - origin.x, self.y1 - origin.y
        t = (ox * ey - oy * ex) / denom
        u = (ox * dy - oy * dx) / denom
        if t < 1e-9 or u < 0.0 or u > 1.0:
            return None
        return t


@dataclass
class World:
    walls: list[Segment] = field(default_factory=list)

    def add_wall(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.walls.append(Segment(x1, y1, x2, y2))

    def add_box(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.add_wall(x1, y1, x2, y1)
        self.add_wall(x2, y1, x2, y2)
        self.add_wall(x2, y2, x1, y2)
        self.add_wall(x1, y2, x1, y1)

    def cast(self, origin: Pose, angle: float, max_range: float) -> float:
        """Distance to the nearest wall along `angle`, capped at `max_range`."""
        best = max_range
        for wall in self.walls:
            d = wall.ray_distance(origin, angle)
            if d is not None and d < best:
                best = d
        return best


def room(width: float = 8.0, height: float = 6.0, door_at: float | None = None,
         pillar: bool = False) -> World:
    """A rectangular room, optionally with a doorway and an interior pillar.

    The pillar matters for scan matching rather than for looks: a plain rectangle is a
    degenerate world to align scans in, because sliding along a flat wall costs almost nothing,
    so the matching has no reason to prefer the true translation. A box in the middle gives the
    scan real geometry to lock onto.
    """
    world = World()
    if door_at is None:
        world.add_box(0.0, 0.0, width, height)
        if pillar:
            world.add_box(3.4, 2.4, 4.0, 4.2)
        return world
    gap = 1.0
    half = gap / 2.0
    world.add_wall(0.0, 0.0, width, 0.0)
    world.add_wall(width, 0.0, width, height)
    world.add_wall(width, height, door_at + half, height)
    world.add_wall(door_at - half, height, 0.0, height)
    world.add_wall(0.0, height, 0.0, 0.0)
    if pillar:
        world.add_box(3.4, 2.4, 4.0, 4.2)
    return world


def corridor(length: float = 10.0, width: float = 2.0) -> World:
    """A straight corridor, which is the shape that makes a mapper's mistakes obvious."""
    world = World()
    world.add_box(0.0, 0.0, length, width)
    return world


@dataclass(frozen=True)
class Scan:
    """One lidar sweep: the pose it was taken from, the beam angles and the ranges."""

    pose: Pose
    angles: tuple[float, ...]
    ranges: tuple[float, ...]
    max_range: float

    def local_points(self) -> list[tuple[float, float]]:
        """Beam endpoints in the sensor's own frame, which is what a matcher works from."""
        return [(r * math.cos(a), r * math.sin(a))
                for a, r in zip(self.angles, self.ranges) if r < self.max_range]

    def points(self) -> list[tuple[float, float]]:
        """Beam endpoints in world coordinates, for the beams that hit something."""
        out = []
        cos_t, sin_t = math.cos(self.pose.theta), math.sin(self.pose.theta)
        for angle, r in zip(self.angles, self.ranges):
            if r >= self.max_range:
                continue
            a = self.pose.theta + angle
            lx, ly = r * math.cos(a), r * math.sin(a)
            out.append((self.pose.x + lx, self.pose.y + ly))
        return out


def sweep(
    world: World,
    pose: Pose,
    beams: int = 360,
    max_range: float = 12.0,
    fov: float = 2 * math.pi,
    noise: float = 0.0,
    seed: int = 0,
) -> Scan:
    """Fire `beams` rays evenly across `fov`, centred on the pose heading."""
    step = fov / beams
    start = -fov / 2.0 + step / 2.0
    angles = tuple(start + i * step for i in range(beams))
    rng = random.Random(seed)
    ranges = []
    for a in angles:
        d = world.cast(pose, pose.theta + a, max_range)
        if noise and d < max_range:
            d = min(max_range, max(0.0, d + rng.gauss(0.0, noise)))
        ranges.append(d)
    return Scan(pose, angles, tuple(ranges), max_range)
