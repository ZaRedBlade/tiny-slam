"""Planning on the grid: inflate the obstacles, then run A* over what is left.

Two details matter more than the search itself. The robot is not a point, so obstacles are
dilated by the robot radius before planning; and the planner must not cut corners diagonally
between two blocked cells, which is the classic way to produce a path that a real robot
cannot drive.
"""

from __future__ import annotations

import heapq
import math

from .grid import OCCUPIED, OccupancyGrid

SQRT2 = math.sqrt(2.0)


def blocked_cells(grid: OccupancyGrid, robot_radius_m: float = 0.0) -> set[tuple[int, int]]:
    """Cells the robot's centre may not enter.

    With a radius of zero this is just the occupied cells. With a radius, every occupied cell
    blocks the disc of that radius around itself, which is the cheap version of a
    configuration-space expansion: correct for a circular robot, and it makes doorways
    narrower by exactly the robot's width, which is the honest cost of having a body.
    """
    occupied = [(cx, cy) for cy in range(grid.height) for cx in range(grid.width)
                if grid.classify(cx, cy) == OCCUPIED]
    if robot_radius_m <= 0:
        return set(occupied)
    cells = int(math.ceil(robot_radius_m / grid.resolution))
    blocked: set[tuple[int, int]] = set()
    offsets = [(dx, dy) for dy in range(-cells, cells + 1) for dx in range(-cells, cells + 1)
               if math.hypot(dx, dy) * grid.resolution <= robot_radius_m + 1e-9]
    for cx, cy in occupied:
        for dx, dy in offsets:
            blocked.add((cx + dx, cy + dy))
    return blocked


def astar(
    grid: OccupancyGrid,
    blocked: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """Shortest 8-connected path from start to goal, or None if there is none.

    Cost is 1 for a step and sqrt(2) for a diagonal, and the heuristic is the octile distance,
    which is admissible for that cost, so the first time the goal leaves the queue the path is
    optimal. A diagonal step is refused when both of the cells beside it are blocked, because
    that move would clip a corner the robot cannot physically fit through.
    """
    if start in blocked or goal in blocked:
        return None
    if start == goal:
        return [start]

    def heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)

    frontier: list[tuple[float, int, tuple[int, int]]] = [(heuristic(start, goal), 0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    best_cost = {start: 0.0}
    counter = 0
    neighbours = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                  (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]

    while frontier:
        _, _, current = heapq.heappop(frontier)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        for dx, dy, step in neighbours:
            nxt = (current[0] + dx, current[1] + dy)
            if not grid.inside(*nxt) or nxt in blocked:
                continue
            if dx and dy:  # no squeezing between two blocked cells
                if (current[0] + dx, current[1]) in blocked and (current[0], current[1] + dy) in blocked:
                    continue
            cost = best_cost[current] + step
            if cost < best_cost.get(nxt, float("inf")):
                best_cost[nxt] = cost
                came_from[nxt] = current
                counter += 1
                heapq.heappush(frontier, (cost + heuristic(nxt, goal), counter, nxt))
    return None


def path_length(grid: OccupancyGrid, path: list[tuple[int, int]]) -> float:
    """Length of a cell path in metres, which is what a person can check against the room."""
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        total += math.hypot(x1 - x0, y1 - y0) * grid.resolution
    return total
