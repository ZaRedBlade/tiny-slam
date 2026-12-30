import math
import unittest

from tinyslam.icp import best_fit_transform, compose, match, nearest, transform
from tinyslam.odometry import Odometry
from tinyslam.world import Pose, room, sweep


def square(size=1.0):
    s = size
    return [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)]


class TransformTests(unittest.TestCase):
    def test_transform_rotates_and_translates(self):
        points = [(1.0, 0.0)]
        moved = transform(points, Pose(2.0, 3.0, math.pi / 2))
        self.assertAlmostEqual(moved[0][0], 2.0, places=9)
        self.assertAlmostEqual(moved[0][1], 4.0, places=9)

    def test_compose_applies_inner_first(self):
        outer = Pose(1.0, 0.0, math.pi / 2)
        inner = Pose(1.0, 0.0, 0.0)
        result = compose(outer, inner)
        self.assertAlmostEqual(result.x, 1.0, places=9)
        self.assertAlmostEqual(result.y, 1.0, places=9)
        self.assertAlmostEqual(result.theta, math.pi / 2, places=9)

    def test_nearest_returns_the_closest_point_and_its_distance(self):
        point, distance = nearest([(0.0, 0.0), (5.0, 0.0)], (1.0, 0.0))
        self.assertEqual(point, (0.0, 0.0))
        self.assertAlmostEqual(distance, 1.0)


class BestFitTests(unittest.TestCase):
    def test_recovers_a_pure_translation(self):
        source = square()
        target = [(x + 2.0, y - 1.0) for x, y in source]
        pose = best_fit_transform(source, target)
        self.assertAlmostEqual(pose.x, 2.0, places=6)
        self.assertAlmostEqual(pose.y, -1.0, places=6)
        self.assertAlmostEqual(pose.theta, 0.0, places=6)

    def test_recovers_a_rotation(self):
        source = square()
        target = transform(source, Pose(0.0, 0.0, math.pi / 4))
        pose = best_fit_transform(source, target)
        self.assertAlmostEqual(pose.theta, math.pi / 4, places=6)

    def test_mismatched_lengths_are_refused(self):
        with self.assertRaises(ValueError):
            best_fit_transform([(0.0, 0.0)], [(0.0, 0.0), (1.0, 1.0)])

    def test_no_points_is_refused(self):
        with self.assertRaises(ValueError):
            best_fit_transform([], [])


class MatchTests(unittest.TestCase):
    def test_recovers_a_small_offset_from_a_good_prior(self):
        world = room(8.0, 6.0, door_at=5.5, pillar=True)
        reference = sweep(world, Pose(2.0, 1.2), beams=180).local_points()
        truth = Pose(2.4, 1.25, 0.02)
        source = sweep(world, truth, beams=180).local_points()
        result = match(source, transform(reference, Pose(2.0, 1.2)), initial=Pose(2.35, 1.2, 0.0))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.pose.x, truth.x, delta=0.05)
        self.assertAlmostEqual(result.pose.y, truth.y, delta=0.05)

    def test_a_scan_with_nothing_in_common_does_not_converge(self):
        reference = [(x * 0.01, y * 0.01) for x, y in square(10.0)]
        source = [(100.0 + x, 100.0 + y) for x, y in square(1.0)]
        result = match(source, reference, initial=Pose(0.0, 0.0, 0.0), max_correspondence=0.5)
        self.assertFalse(result.converged)

    def test_empty_input_is_refused(self):
        with self.assertRaises(ValueError):
            match([], [(0.0, 0.0)])


class OdometryTests(unittest.TestCase):
    def test_steps_forward_by_the_nominal_amount(self):
        odom = Odometry(step_forward=0.5, sigma_forward=0.0, sigma_left=0.0, sigma_turn=0.0)
        pose = odom.next_pose(Pose(0.0, 0.0, 0.0))
        self.assertAlmostEqual(pose.x, 0.5, places=9)

    def test_noise_is_repeatable_with_a_seed(self):
        a = Odometry(seed=3).next_pose(Pose(0.0, 0.0, 0.0))
        b = Odometry(seed=3).next_pose(Pose(0.0, 0.0, 0.0))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
