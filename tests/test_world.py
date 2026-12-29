import math
import unittest

from tinyslam.world import Pose, Segment, World, corridor, room, sweep


class SegmentTests(unittest.TestCase):
    def test_straight_ahead_hits_the_wall(self):
        wall = Segment(5.0, -1.0, 5.0, 1.0)
        self.assertAlmostEqual(wall.ray_distance(Pose(0.0, 0.0), 0.0), 5.0)

    def test_ray_pointing_away_misses(self):
        wall = Segment(5.0, -1.0, 5.0, 1.0)
        self.assertIsNone(wall.ray_distance(Pose(0.0, 0.0), math.pi))

    def test_ray_beside_the_wall_misses(self):
        wall = Segment(5.0, -1.0, 5.0, 1.0)
        self.assertIsNone(wall.ray_distance(Pose(0.0, 3.0), 0.0))

    def test_parallel_ray_misses(self):
        wall = Segment(0.0, 2.0, 5.0, 2.0)
        self.assertIsNone(wall.ray_distance(Pose(0.0, 0.0), 0.0))

    def test_ray_starting_on_the_wall_does_not_hit_it(self):
        wall = Segment(5.0, -1.0, 5.0, 1.0)
        self.assertIsNone(wall.ray_distance(Pose(5.0, 0.0), 0.0))


class WorldTests(unittest.TestCase):
    def test_room_from_the_centre(self):
        world = room(10.0, 10.0)
        self.assertAlmostEqual(world.cast(Pose(5.0, 5.0), 0.0, 20.0), 5.0)
        self.assertAlmostEqual(world.cast(Pose(5.0, 5.0), math.pi, 20.0), 5.0)
        self.assertAlmostEqual(world.cast(Pose(5.0, 5.0), math.pi / 2, 20.0), 5.0)

    def test_room_from_a_corner_is_the_diagonal(self):
        world = room(4.0, 3.0)
        d = world.cast(Pose(0.0, 0.0), math.atan2(3.0, 4.0), 20.0)
        self.assertAlmostEqual(d, 5.0)

    def test_max_range_caps_the_answer(self):
        world = room(20.0, 20.0)
        self.assertEqual(world.cast(Pose(10.0, 10.0), 0.0, 2.0), 2.0)

    def test_doorway_lets_the_beam_through(self):
        world = room(8.0, 6.0, door_at=4.0)
        straight_up = world.cast(Pose(4.0, 3.0), math.pi / 2, 30.0)
        self.assertEqual(straight_up, 30.0)  # nothing between it and max range
        off_centre = world.cast(Pose(2.0, 3.0), math.pi / 2, 30.0)
        self.assertAlmostEqual(off_centre, 3.0)

    def test_corridor_width(self):
        world = corridor(10.0, 2.0)
        self.assertAlmostEqual(world.cast(Pose(5.0, 1.0), math.pi / 2, 30.0), 1.0)


class PoseTests(unittest.TestCase):
    def test_move_forward_along_heading(self):
        p = Pose(0.0, 0.0, math.pi / 2).moved(forward=2.0)
        self.assertAlmostEqual(p.x, 0.0, places=6)
        self.assertAlmostEqual(p.y, 2.0, places=6)

    def test_move_left_is_perpendicular(self):
        p = Pose(0.0, 0.0, 0.0).moved(left=1.0)
        self.assertAlmostEqual(p.y, 1.0, places=6)
        self.assertAlmostEqual(p.x, 0.0, places=6)

    def test_turn_adds_to_theta(self):
        self.assertAlmostEqual(Pose(0, 0, 0.5).moved(turn=0.25).theta, 0.75)


class SweepTests(unittest.TestCase):
    def test_beam_count_and_full_turn(self):
        scan = sweep(room(8.0, 6.0), Pose(4.0, 3.0), beams=90)
        self.assertEqual(len(scan.angles), 90)
        self.assertEqual(len(scan.ranges), 90)
        self.assertAlmostEqual(scan.angles[0], -math.pi + math.pi / 90, places=9)

    def test_beam_down_the_middle_of_a_corridor(self):
        scan = sweep(corridor(10.0, 2.0), Pose(1.0, 1.0), beams=4, fov=0.0)
        # a zero-width field of view fires all beams along the heading
        self.assertTrue(all(r == 9.0 for r in scan.ranges))

    def test_points_skip_beams_that_reached_max_range(self):
        scan = sweep(room(8.0, 6.0, door_at=4.0), Pose(4.0, 3.0), beams=8, max_range=2.0)
        self.assertEqual(scan.points(), [])

    def test_noise_stays_inside_the_range(self):
        scan = sweep(room(8.0, 6.0), Pose(4.0, 3.0), beams=180, noise=0.05, seed=3)
        self.assertTrue(all(0.0 <= r <= scan.max_range for r in scan.ranges))
        self.assertNotEqual(list(scan.ranges), list(sweep(room(8.0, 6.0), Pose(4.0, 3.0), beams=180).ranges))


if __name__ == "__main__":
    unittest.main()
