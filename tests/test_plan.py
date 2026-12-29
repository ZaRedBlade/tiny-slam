import math
import unittest

from tinyslam.grid import OccupancyGrid
from tinyslam.plan import astar, blocked_cells, path_length


def empty_grid(width=40, height=40, resolution=0.1):
    return OccupancyGrid(width=width, height=height, resolution=resolution)


def wall(grid, cx, y0, y1):
    for cy in range(y0, y1):
        grid.add(cx, cy, 5.0)


class InflationTests(unittest.TestCase):
    def test_zero_radius_blocks_only_occupied_cells(self):
        grid = empty_grid()
        grid.add(5, 5, 5.0)
        self.assertEqual(blocked_cells(grid, 0.0), {(5, 5)})

    def test_radius_expands_the_blocked_area(self):
        grid = empty_grid(resolution=0.1)
        grid.add(5, 5, 5.0)
        blocked = blocked_cells(grid, 0.2)
        self.assertIn((5, 5), blocked)
        self.assertIn((7, 5), blocked)   # 0.2 m away
        self.assertNotIn((9, 5), blocked)  # 0.4 m away
        self.assertGreater(len(blocked), 5)

    def test_a_free_map_blocks_nothing(self):
        self.assertEqual(blocked_cells(empty_grid(), 0.3), set())


class AStarTests(unittest.TestCase):
    def test_straight_line_on_an_empty_grid(self):
        grid = empty_grid()
        path = astar(grid, set(), (2, 2), (2, 6))
        self.assertEqual(path[0], (2, 2))
        self.assertEqual(path[-1], (2, 6))
        self.assertEqual(len(path), 5)
        self.assertAlmostEqual(path_length(grid, path), 0.4)

    def test_start_equal_to_goal(self):
        self.assertEqual(astar(empty_grid(), set(), (3, 3), (3, 3)), [(3, 3)])

    def test_blocked_goal_has_no_route(self):
        grid = empty_grid()
        self.assertIsNone(astar(grid, {(5, 5)}, (1, 1), (5, 5)))

    def test_a_wall_with_one_gap_forces_the_path_through_it(self):
        grid = empty_grid(width=20, height=20)
        wall(grid, 10, 0, 9)      # wall from y=0 to y=8
        wall(grid, 10, 10, 20)    # gap at y=9
        blocked = blocked_cells(grid, 0.0)
        path = astar(grid, blocked, (2, 2), (18, 2))
        self.assertIsNotNone(path)
        self.assertTrue(any(cx == 10 and cy == 9 for cx, cy in path))

    def test_a_sealed_wall_leaves_no_route(self):
        grid = empty_grid(width=20, height=20)
        wall(grid, 10, 0, 20)
        self.assertIsNone(astar(grid, blocked_cells(grid, 0.0), (2, 2), (18, 2)))

    def test_diagonal_steps_are_used_when_the_way_is_clear(self):
        grid = empty_grid(width=20, height=20)
        path = astar(grid, set(), (2, 2), (7, 7))
        self.assertEqual(len(path), 6)  # five diagonal steps, no staircase

    def test_no_cutting_between_two_blocked_cells(self):
        grid = empty_grid(width=10, height=10)
        blocked = {(3, 2), (2, 3)}
        path = astar(grid, blocked, (2, 2), (3, 3))
        self.assertIsNotNone(path)
        self.assertGreater(len(path), 2)  # it has to go around, not squeeze through

    def test_path_stays_inside_the_grid(self):
        grid = empty_grid(width=12, height=12)
        path = astar(grid, set(), (0, 0), (11, 11))
        for cx, cy in path:
            self.assertTrue(grid.inside(cx, cy))


class PathLengthTests(unittest.TestCase):
    def test_diagonal_counts_root_two(self):
        grid = empty_grid(resolution=1.0)
        self.assertAlmostEqual(path_length(grid, [(0, 0), (1, 1)]), math.sqrt(2))

    def test_single_cell_path_is_zero(self):
        self.assertEqual(path_length(empty_grid(), [(4, 4)]), 0.0)


if __name__ == "__main__":
    unittest.main()
