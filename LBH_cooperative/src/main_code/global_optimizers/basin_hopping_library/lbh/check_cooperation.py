"""Synthetic checks of coordination, concurrency, restart accounting and target attribution.

Run as a module from the project root. No LJ optimisation, campaign or output files.
"""

import multiprocessing as mp
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ..parallel_cooperative_LBH import parallel_cooperative_lbh
from ..base_camp import BaseCamp, WorkerLink
from ..config import CooperationConfig, LBHConfig, BenchmarkConfig
from .. import LBH
import numpy as np


class FlatProblem:
    """Five synthetic points with constant zero energy and an identity relaxation."""

    n_atoms = 5
    characteristic_distance = 1.0
    potential_function_type = "flat"
    potential = SimpleNamespace(potential_parameters=())

    @staticmethod
    def potential_function(distances):
        """Return a zero contribution per pair to force predictable expirations."""
        return np.zeros_like(distances)

    @staticmethod
    def local_optimizer_wrapper(coords):
        """Pass coordinates through without an optimisation."""
        return coords


def _race(camp, worker, gate, winners):
    """Make simultaneous requests in separate processes, including duplicates."""
    gate.wait(timeout=45)
    for _ in range(2):
        claim, _ = camp.expire(worker)
        if claim is not None:
            winners[worker] += 1


class CooperationTests(unittest.TestCase):
    """Exercise exact edge cases in one process and race conditions under spawn."""

    def setUp(self):
        """Build a reproducible stand-in for a relaxed five-atom configuration."""
        self.ctx = mp.get_context("spawn")
        self.x = np.arange(15, dtype=float).reshape(5, 3)

    def test_policy(self):
        """Check floor rounding, the independent control and invalid policies."""
        self.assertEqual(CooperationConfig(workers=5).quota, 2)
        self.assertEqual(CooperationConfig(adoption_fraction=0).quota, 0)
        for kwargs in (
            dict(workers=1),
            dict(warmup_episodes=-1),
            dict(adoption_fraction=1.1),
            dict(min_global_improvement=0),
            dict(max_adoptions_per_worker=2),
        ):
            with self.assertRaises(ValueError):
                CooperationConfig(**kwargs)

    def test_warmup_and_renewal(self):
        """Faster walkers keep restarting. Only genuinely lower records renew slots."""
        camp = BaseCamp(self.ctx, CooperationConfig(), 5)
        self.assertEqual(camp.publish(0, 0, -1, self.x), 1)
        for worker in [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 4, 4]:
            self.assertEqual(camp.expire(worker), (None, False))
        claim, opened = camp.expire(5)
        self.assertTrue(opened)
        self.assertEqual(claim.remaining, 2)
        claim.coords[:] = 0
        self.assertIsNone(camp.expire(0)[0])  # Donor.
        self.assertIsNone(camp.expire(5)[0])  # Already adopted.
        np.testing.assert_array_equal(camp.expire(1)[0].coords, self.x)
        self.assertEqual(camp.expire(2)[0].remaining, 0)
        self.assertIsNone(camp.publish(0, 3, -1.000006, self.x))
        self.assertEqual(camp.snapshot()["best_energy"], -1.000006)
        self.assertIsNone(camp.expire(3)[0])
        self.assertEqual(camp.publish(3, 4, -1.000012, self.x + 1), 2)
        self.assertEqual(camp.expire(5)[0].generation, 2)
        self.assertEqual(camp.publish(4, 5, -2, self.x + 2), 3)
        latest = camp.expire(5)[0]
        self.assertEqual((latest.donor, latest.remaining), (4, 2))
        np.testing.assert_array_equal(latest.coords, self.x + 2)
        self.assertIsNone(camp.publish(3, 6, -1, self.x))
        self.assertEqual(camp.snapshot()["generation"], 3)

    def test_expiry_and_target(self):
        """An adopted minimum resets counters, skips relaxation and gets no discovery credit."""
        camp = BaseCamp(self.ctx, CooperationConfig(workers=2, warmup_episodes=1), 5)
        camp.publish(0, 0, -2, self.x)
        camp.expire(0, restarting=False)
        problem = FlatProblem()
        config = LBHConfig(max_iter=6, global_patience=2)
        preset = BenchmarkConfig(
            target=-2, reference_energy=None, coordinates=False
        ).preset(problem, config)
        with (
            patch.object(LBH, "generate_restart", return_value=(self.x.copy(), 1)),
            patch.object(
                LBH, "relax_and_evaluate", return_value=(self.x.copy(), 0.0, 0.0, 0.0)
            ),
        ):
            result = LBH.run_sequential(
                5,
                42,
                6,
                None,
                {},
                config=preset,
                problem_factory=lambda *_: problem,
                worker_link=WorkerLink(camp, 1),
            )
        s = result.summary
        self.assertEqual(
            (s["episodes"], s["random_restarts"], s["local_relaxations"]), (3, 1, 8)
        )
        self.assertEqual([a["iteration"] for a in s["adoptions"]], [2])
        self.assertEqual(s["first_target"]["kind"], "adoption")
        self.assertIsNone(s["first_discovery"])
        self.assertEqual(camp.snapshot()["expirations"], (1, 3))
        self.assertEqual(result.best_energy, -2)

    def test_concurrent_claims(self):
        """Six processes competing twice must produce exactly three distinct winners."""
        camp = BaseCamp(self.ctx, CooperationConfig(warmup_episodes=0), 5)
        camp.publish(0, 0, -1, self.x)
        gate, winners = self.ctx.Barrier(6), self.ctx.RawArray("i", 6)
        children = [
            self.ctx.Process(target=_race, args=(camp, i, gate, winners))
            for i in range(6)
        ]
        try:
            for child in children:
                child.start()
            for child in children:
                child.join(60)
                self.assertEqual(child.exitcode, 0)
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                    child.join()
        self.assertEqual(winners[0], 0)
        self.assertEqual((sum(winners), max(winners)), (3, 1))

    def test_zero_quota_matches_independent(self):
        """Disable adoption and compare every proposed structure for a fixed seed."""
        policy = CooperationConfig(workers=2, adoption_fraction=0)
        camp = BaseCamp(self.ctx, policy, 5)
        problem = FlatProblem()
        config = LBHConfig(max_iter=9, global_patience=3)
        preset = BenchmarkConfig(
            target=None, reference_energy=None, coordinates=False
        ).preset(problem, config)
        trajectories = []
        for link in (None, WorkerLink(camp, 0)):
            frames = []

            def capture(coords, *_):
                frames.append(coords.copy())
                return coords, 0.0, 0.0, 0.0

            with patch.object(LBH, "relax_and_evaluate", side_effect=capture):
                outcome = LBH.run_sequential(
                    5,
                    42,
                    9,
                    None,
                    {},
                    config=preset,
                    problem_factory=lambda *_: problem,
                    worker_link=link,
                )
                self.assertEqual(outcome.summary["random_restarts"], 2)
            trajectories.append(frames)
        np.testing.assert_array_equal(*trajectories)

    def test_spawn_runner(self):
        """Verify two actual processes and independent budgets with a synthetic model."""
        team = parallel_cooperative_lbh(
            FlatProblem(),
            LBHConfig(max_iter=7, global_patience=2),
            CooperationConfig(workers=2, warmup_episodes=0),
            seed_start=100,
            target=0,
            verbose=False,
        )
        self.assertEqual(team.first_target["iteration"], 0)
        self.assertEqual(team.record["expirations"], (3, 3))
        self.assertEqual([r.summary["seed"] for r in team.walkers], [100, 101])
        self.assertEqual(sum(len(w.summary["adoptions"]) for w in team.walkers), 1)
        self.assertEqual(sum(w.summary["attempts"] for w in team.walkers), 14)


if __name__ == "__main__":
    unittest.main()
