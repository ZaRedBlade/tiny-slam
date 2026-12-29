import math
import unittest

from tinyslam.grid import (FREE, OCCUPIED, UNKNOWN, OccupancyGrid, bresenham,
                           log_odds_to_probability, to_png)
from tinyslam.world import Pose, room, sweep


def straight_scan(distance=2.0, beams=3):
    """A scan whose beams all point at +x and hit something `distance` metres away."""
    world = room(10.0, 10.0)
    pose = Pose(1.0, 5.0, 0.0)
    return sweep(world, pose, beams=beams, fov=0.0, max_range=20.0)


class LogOddsTests(unittest.TestCase):
    def test_zero_is_a_coin_flip(self):
        self.assertAlmostEqual(log_odds_to_probability(0.0), 0.5)

    def test_positive_leans_occupied(self):
        self.assertGreater(log_odds_to_probability(1.0), 0.5)
        self.assertLess(log_odds_to_probability(-1.0), 0.5)

    def test_extremes_stay_inside_zero_and_one(self):
        # float64 saturates long before the maths does: 1 - 1/(1+e^50) rounds to exactly 1
        for l in (0.0, 5.0, 50.0):
            self.assertLessEqual(log_odds_to_probability(l), 1.0)
            self.assertGreaterEqual(log_odds_to_probability(l), 0.5)
        for l in (-5.0, -50.0):
            self.assertGreaterEqual(log_odds_to_probability(l), 0.0)
            self.assertLessEqual(log_odds_to_probability(l), 0.5)

    def test_one_miss_is_not_enough_to_call_a_cell_free(self):
        # LOG_ODDS_MISS is -0.4, which is p=0.40: a single grazing beam should leave doubt
        self.assertAlmostEqual(log_odds_to_probability(-0.4), 0.40, places=2)


class BresenhamTests(unittest.TestCase):
    def test_includes_both_ends(self):
        cells = bresenham(0, 0, 3, 0)
        self.assertEqual(cells, [(0, 0), (1, 0), (2, 0), (3, 0)])

    def test_single_cell(self):
        self.assertEqual(bresenham(2, 2, 2, 2), [(2, 2)])

    def test_diagonal(self):
        self.assertEqual(bresenham(0, 0, 2, 2), [(0, 0), (1, 1), (2, 2)])

    def test_walks_backwards(self):
        self.assertEqual(bresenham(2, 0, 0, 0), [(2, 0), (1, 0), (0, 0)])

    def test_steep_line_has_no_gaps(self):
        cells = bresenham(0, 0, 3, 9)
        self.assertEqual(len(cells), 10)
        for (x0, y0), (x1, y1) in zip(cells, cells[1:]):
            self.assertLessEqual(abs(x1 - x0) + abs(y1 - y0), 2)


class GridTests(unittest.TestCase):
    def setUp(self):
        self.grid = OccupancyGrid(width=100, height=100, resolution=0.1)

    def test_world_to_cell_round_trip(self):
        cx, cy = self.grid.to_cell(1.05, 2.55)
        self.assertEqual((cx, cy), (10, 25))
        x, y = self.grid.to_world(10, 25)
        self.assertAlmostEqual(x, 1.05)
        self.assertAlmostEqual(y, 2.55)

    def test_negative_coordinates_floor(self):
        self.assertEqual(self.grid.to_cell(-0.01, -0.01), (-1, -1))

    def test_outside_cells_are_ignored(self):
        self.grid.add(-5, 900, 1.0)
        self.assertEqual(sum(abs(c) for c in self.grid.cells), 0.0)

    def test_cells_clamp(self):
        for _ in range(100):
            self.grid.add(5, 5, 1.0)
        self.assertEqual(self.grid.get(5, 5), 5.0)

    def test_a_fresh_grid_is_unknown(self):
        self.assertEqual(self.grid.classify(10, 10), UNKNOWN)

    def test_classify_thresholds(self):
        self.grid.add(10, 10, 2.0)
        self.assertEqual(self.grid.classify(10, 10), OCCUPIED)
        self.grid.add(11, 10, -2.0)
        self.assertEqual(self.grid.classify(11, 10), FREE)


class IntegrateTests(unittest.TestCase):
    def test_one_beam_marks_the_end_occupied(self):
        grid = OccupancyGrid(width=200, height=120, resolution=0.1)
        grid.integrate(straight_scan(beams=1))
        # pose at (1.0, 5.0) heading +x, the far wall is at x=10, so the hit lands there
        end = grid.to_cell(10.0, 5.0)
        self.assertEqual(grid.classify(*end), OCCUPIED)

    def test_repeated_sweeps_make_the_path_free(self):
        grid = OccupancyGrid(width=200, height=120, resolution=0.1)
        for _ in range(3):
            grid.integrate(straight_scan(beams=1))
        self.assertEqual(grid.classify(*grid.to_cell(1.0, 5.0)), FREE)

    def test_cells_beyond_the_hit_stay_unknown(self):
        grid = OccupancyGrid(width=200, height=120, resolution=0.1)
        grid.integrate(straight_scan(beams=1))
        beyond = grid.to_cell(10.5, 5.0)
        self.assertEqual(grid.classify(*beyond), UNKNOWN)

    def test_beams_that_reach_max_range_mark_a_free_path_only(self):
        world = room(10.0, 10.0)
        scan = sweep(world, Pose(5.0, 5.0, 0.0), beams=1, fov=0.0, max_range=1.0)
        grid = OccupancyGrid(width=200, height=200, resolution=0.1)
        for _ in range(3):
            grid.integrate(scan)
        self.assertEqual(grid.classify(*grid.to_cell(5.5, 5.0)), FREE)
        self.assertEqual(grid.counts()[OCCUPIED], 0)

    def test_two_sweeps_accumulate_evidence(self):
        grid = OccupancyGrid(width=200, height=120, resolution=0.1)
        scan = straight_scan(beams=1)
        grid.integrate(scan)
        once = grid.get(*grid.to_cell(9.0, 5.0))
        grid.integrate(scan)
        twice = grid.get(*grid.to_cell(9.0, 5.0))
        self.assertAlmostEqual(twice, min(5.0, once * 2))

    def test_whole_sweep_produces_a_map_with_every_kind_of_cell(self):
        grid = OccupancyGrid(width=120, height=100, resolution=0.1)
        grid.integrate(sweep(room(8.0, 6.0), Pose(2.0, 2.0), beams=180))
        counts = grid.counts()
        self.assertGreater(counts[OCCUPIED], 0)
        self.assertGreater(counts[FREE], 0)
        self.assertGreater(counts[UNKNOWN], 0)


class PngTests(unittest.TestCase):
    def test_png_signature_and_dimensions(self):
        grid = OccupancyGrid(width=12, height=7, resolution=0.5)
        grid.integrate(straight_scan(beams=1))
        data = to_png(grid)
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(int.from_bytes(data[16:20], "big"), 12)
        self.assertEqual(int.from_bytes(data[20:24], "big"), 7)

    def test_unknown_cells_are_grey(self):
        import zlib
        grid = OccupancyGrid(width=2, height=2, resolution=1.0)
        data = to_png(grid)
        # find the IDAT payload and inflate it: two rows, each a filter byte then two pixels
        idx = data.index(b"IDAT")
        length = int.from_bytes(data[idx - 4:idx], "big")
        raw = zlib.decompress(data[idx + 4:idx + 4 + length])
        self.assertEqual(raw, b"\x00\x7f\x7f\x00\x7f\x7f")


if __name__ == "__main__":
    unittest.main()
