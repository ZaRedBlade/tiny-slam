"""The occupancy grid: log-odds cells, updated by tracing each beam.

A cell holds a log-odds value rather than a probability, because that is what makes the
update a sum: evidence for "occupied" adds, evidence for "free" subtracts, and the cell
never saturates to exactly 0 or 1 the way a naive probability update does. Everything the
mapper believes can then be read back as a probability at any time.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field

from .world import Scan

# Standard values from occupancy-grid mapping: a hit is stronger evidence than a miss,
# because a miss can come from a beam grazing a surface at a shallow angle.
LOG_ODDS_HIT = 0.85
LOG_ODDS_MISS = -0.40
LOG_ODDS_MIN = -5.0
LOG_ODDS_MAX = 5.0

FREE = "free"
OCCUPIED = "occupied"
UNKNOWN = "unknown"


def log_odds_to_probability(l: float) -> float:
    return 1.0 - 1.0 / (1.0 + math.exp(l))


@dataclass
class OccupancyGrid:
    width: int
    height: int
    resolution: float  # metres per cell
    origin: tuple[float, float] = (0.0, 0.0)  # world position of cell (0, 0)'s corner
    cells: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cells:
            self.cells = [0.0] * (self.width * self.height)

    # -- coordinates ------------------------------------------------------

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor((x - self.origin[0]) / self.resolution)),
                int(math.floor((y - self.origin[1]) / self.resolution)))

    def to_world(self, cx: int, cy: int) -> tuple[float, float]:
        return (self.origin[0] + (cx + 0.5) * self.resolution,
                self.origin[1] + (cy + 0.5) * self.resolution)

    def inside(self, cx: int, cy: int) -> bool:
        return 0 <= cx < self.width and 0 <= cy < self.height

    def get(self, cx: int, cy: int) -> float:
        return self.cells[cy * self.width + cx]

    def add(self, cx: int, cy: int, delta: float) -> None:
        if not self.inside(cx, cy):
            return
        i = cy * self.width + cx
        self.cells[i] = min(LOG_ODDS_MAX, max(LOG_ODDS_MIN, self.cells[i] + delta))

    def probability(self, cx: int, cy: int) -> float:
        return log_odds_to_probability(self.get(cx, cy))

    def classify(self, cx: int, cy: int, occupied_at: float = 0.65, free_at: float = 0.35) -> str:
        p = self.probability(cx, cy)
        if p >= occupied_at:
            return OCCUPIED
        if p <= free_at:
            return FREE
        return UNKNOWN

    def counts(self) -> dict[str, int]:
        out = {FREE: 0, OCCUPIED: 0, UNKNOWN: 0}
        for cy in range(self.height):
            for cx in range(self.width):
                out[self.classify(cx, cy)] += 1
        return out

    # -- mapping ----------------------------------------------------------

    def integrate(self, scan: Scan) -> None:
        """Trace every beam: cells along the way get a miss, the last cell gets a hit."""
        start = self.to_cell(scan.pose.x, scan.pose.y)
        for angle, r in zip(scan.angles, scan.ranges):
            a = scan.pose.theta + angle
            cells = self.ray_cells(scan.pose.x, scan.pose.y,
                                   scan.pose.x + r * math.cos(a),
                                   scan.pose.y + r * math.sin(a))
            if not cells:
                continue
            hit = r < scan.max_range
            for cx, cy in cells[:-1]:
                self.add(cx, cy, LOG_ODDS_MISS)
            last = cells[-1]
            self.add(last[0], last[1], LOG_ODDS_HIT if hit else LOG_ODDS_MISS)

    def ray_cells(self, x0: float, y0: float, x1: float, y1: float) -> list[tuple[int, int]]:
        """Every cell the ray from (x0, y0) to (x1, y1) passes through.

        This is the Amanatides-Woo voxel traversal: step to whichever cell boundary the ray
        reaches first and repeat. Unlike a line rasteriser it visits every cell the ray
        actually crosses, including corner clips, so a sweep does not leave one-cell gaps in
        a wall that a second sweep then has to fill.
        """
        cells: list[tuple[int, int]] = []
        cx, cy = self.to_cell(x0, y0)
        ex, ey = self.to_cell(x1, y1)
        dx, dy = x1 - x0, y1 - y0
        step_x = 1 if dx > 0 else -1
        step_y = 1 if dy > 0 else -1
        inf = float("inf")
        if dx == 0:
            t_max_x, t_delta_x = inf, inf
        else:
            next_x = self.origin[0] + (cx + (1 if dx > 0 else 0)) * self.resolution
            t_max_x = (next_x - x0) / dx
            t_delta_x = self.resolution / abs(dx)
        if dy == 0:
            t_max_y, t_delta_y = inf, inf
        else:
            next_y = self.origin[1] + (cy + (1 if dy > 0 else 0)) * self.resolution
            t_max_y = (next_y - y0) / dy
            t_delta_y = self.resolution / abs(dy)
        guard = 4 * (self.width + self.height) + 8
        for _ in range(guard):
            cells.append((cx, cy))
            if cx == ex and cy == ey:
                break
            if t_max_x < t_max_y:
                cx += step_x
                t_max_x += t_delta_x
            else:
                cy += step_y
                t_max_y += t_delta_y
        return cells


def bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """The cells a line passes through, both ends included.

    This is the cell traversal the mapper uses for every beam. It is not a supercover
    traversal, so a line that clips a cell corner can skip it; at the resolutions used here
    (5 cm) that shows up as a one-cell gap in a wall that a second sweep fills in.
    """
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            return cells
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def to_png(grid: OccupancyGrid, scale: int = 1, path: list[tuple[int, int]] | None = None) -> bytes:
    """Render the grid as an 8-bit greyscale PNG: free white, occupied black, unknown grey.

    `scale` repeats each cell into an n x n block. A 5 cm grid over a small room is only a
    couple of hundred pixels wide, which is correct and unreadable; the block repeat is
    nearest-neighbour scaling without a resampling library. A planned `path` is drawn in
    mid-grey so it reads against both the black walls and the white free space.
    """
    on_path = set(path or [])
    if scale < 1:
        raise ValueError("scale must be 1 or more")
    rows = []
    for cy in range(grid.height - 1, -1, -1):  # image rows go down, world y goes up
        row = bytearray()
        for cx in range(grid.width):
            kind = grid.classify(cx, cy)
            shade = 255 if kind == FREE else 0 if kind == OCCUPIED else 127
            if (cx, cy) in on_path:
                shade = 150
            row.extend(bytes([shade]) * scale)
        for _ in range(scale):
            rows.append(bytes(row))
    return encode_png(grid.width * scale, grid.height * scale, rows)


def encode_png(width: int, height: int, rows: list[bytes]) -> bytes:
    def chunk(tag: bytes, body: bytes) -> bytes:
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = b"".join(b"\x00" + row for row in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
