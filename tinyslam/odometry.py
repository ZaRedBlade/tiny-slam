"""Wheel odometry: a good prior and a bad position estimate, which is exactly its job.

Odometry integrates motion and accumulates error without bound. Scan matching corrects the
error but needs a starting guess close enough to be in the right basin. So the two are used
together, and that is what the slam command does: odometry proposes, ICP disposes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .world import Pose


@dataclass
class Odometry:
    step_forward: float = 0.5
    sigma_forward: float = 0.02      # metres of error per step, 1 sigma
    sigma_left: float = 0.01
    sigma_turn: float = 0.005        # radians per step
    seed: int = 0

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def next_pose(self, previous: Pose) -> Pose:
        """One step of dead reckoning: the nominal motion plus what the wheels got wrong."""
        return previous.moved(
            forward=self.step_forward + self._rng.gauss(0.0, self.sigma_forward),
            left=self._rng.gauss(0.0, self.sigma_left),
            turn=self._rng.gauss(0.0, self.sigma_turn),
        )
