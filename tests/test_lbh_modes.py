"""Regression tests for LJ V38 and tapered OP V2 on the benchmarking branch.

From the repository root run
    python -m unittest discover -s tests -p 'test_lbh*.py' -v

Numerical checks use six atoms and at most two processes. No campaign or
highscore files are written. Benchmark JSON is isolated in a temporary folder.
"""
import contextlib
import io
import json
import math
import multiprocessing as mp
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.benchmarking import benchmark_utilities as utilities
from src.benchmarking.run_benchmarks import bench_lbh, bench_lbh_parallel
from src.main_code.classes import LennardJones, OscillatingPair
from src.main_code.global_optimizers.basin_hopping_library import LBH
from src.main_code.global_optimizers.basin_hopping_library.config import (
    ParallelConfig, ProblemConfig, lbh_defaults,
)


def problem_for(name):
    return ProblemConfig(6, {"LJ": LennardJones, "OP": OscillatingPair}[name]())


class TestLBHSearch(unittest.TestCase):
    def assert_result(self, problem, result):
        self.assertIsNotNone(result)
        x = result.best_coords
        self.assertEqual(x.shape, (problem.n_atoms, 3))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(math.isfinite(result.best_energy))
        self.assertAlmostEqual(result.best_energy, problem.potential.potential(x), places=7)
        self.assertEqual(result.best_energy, result.summary["best_energy"])
        self.assertTrue(0 <= result.best_iteration <= result.summary["attempts"])
        if problem.potential_function_type == "OP":
            self.assertTrue(LBH._op_connected(x, LBH._op_interaction_range(problem)))

    def check_sequential(self, name):
        problem = problem_for(name)
        profile = lbh_defaults(problem, sequential=True)
        self.assertFalse(profile.parallel.cooperative)
        self.assertEqual((profile.parallel.workers, profile.parallel.runs), (1, 1))
        search = replace(profile.search, max_iter=4)
        with patch.object(LBH, "BaseCamp", side_effect=AssertionError("unexpected sharing")), \
                patch.object(LBH, "ProcessPoolExecutor", side_effect=AssertionError("unexpected pool")):
            first = LBH.layered_basin_hopping(problem, search, seed=18)
            replay = LBH.layered_basin_hopping(problem, search, seed=18)
        self.assert_result(problem, first)
        self.assertEqual(first.summary["attempts"], 4)
        self.assertEqual(first.summary["adoptions"], 0)
        np.testing.assert_allclose(first.best_coords, replay.best_coords, atol=1e-8, rtol=1e-8)
        self.assertAlmostEqual(first.best_energy, replay.best_energy, places=7)

    def test_lj_sequential(self):
        self.check_sequential("LJ")

    def test_op_sequential(self):
        self.check_sequential("OP")

    def check_parallel(self, name):
        # Before warmup, each team member should match its own seeded single walk.
        problem = problem_for(name)
        profile = lbh_defaults(problem, workers=2)
        search = replace(profile.search, max_iter=3)
        team = replace(profile.parallel, seed_start=20)
        self.assertTrue(team.cooperative)
        results = LBH.parallel_layered_basin_hopping(problem, search, parallel=team)
        self.assertEqual(len(results), 2)
        for worker, result in enumerate(results):
            self.assert_result(problem, result)
            self.assertEqual(result.summary["worker_id"], worker)
            self.assertEqual(result.summary["seed"], 20 + worker)
            self.assertEqual(result.summary["attempts"], 3)
            self.assertEqual(result.summary["adoptions"], 0)
            single = LBH.layered_basin_hopping(problem, search, seed=20 + worker)
            self.assertAlmostEqual(result.best_energy, single.best_energy, places=6)

    def test_lj_parallel(self):
        self.check_parallel("LJ")

    def test_op_parallel(self):
        self.check_parallel("OP")

    def test_profile_selection(self):
        for name, patience, cn, betas, multipliers, kind, warmup, fraction in (
            ("LJ", 2000, 9, (2, 1.2, 1), (1, 2, 1), "beta", 2, 0.5),
            ("OP", 5000, 10, (5, 5, 5), (3, 5, 3), "uniform", 1, 1.0),
        ):
            with self.subTest(potential=name):
                problem = problem_for(name)
                profile = lbh_defaults(problem, workers=4)
                cfg, policy = profile.search, profile.parallel
                self.assertEqual(cfg, lbh_defaults(problem, sequential=True).search)
                self.assertEqual((cfg.global_patience, cfg.surface_cn_less_than), (patience, cn))
                layers = (cfg.surface, cfg.intermediate, cfg.core)
                self.assertEqual(tuple(x.beta for x in layers), betas)
                self.assertEqual(tuple(x.patience_multiplier for x in layers), multipliers)
                self.assertEqual({x.magnitude_kind for x in layers}, {kind})
                self.assertEqual((policy.warmup_episodes, policy.adoption_fraction), (warmup, fraction))
                self.assertFalse(policy.allow_self_adoption)

    def test_worker_validation(self):
        problem = problem_for("LJ")
        with self.assertRaises(TypeError):
            LBH.parallel_layered_basin_hopping(problem)
        for workers in (0, 1, -2, True, 2.5):
            with self.subTest(workers=workers), self.assertRaises((ValueError, TypeError)):
                lbh_defaults(problem, workers=workers)
        with self.assertRaises(ValueError):
            ParallelConfig(workers=3, runs=4, cooperative=True)

    def test_op_rejects_detached_group(self):
        problem = problem_for("OP")
        limit = LBH._op_interaction_range(problem)
        x = np.zeros((6, 3))
        x[:, 0] = np.arange(6) * (limit * 0.6)
        self.assertTrue(LBH._op_connected(x, limit))
        x[3:, 0] += 2 * limit
        # Each atom still has a neighbour, but the two groups are disconnected.
        self.assertFalse(LBH._op_connected(x, limit))
        p = replace(problem, local_optimizer_wrapper=lambda coords: x.copy())
        cfg = replace(lbh_defaults(p, sequential=True).search, op_max_start_draws=2)
        with patch.object(LBH, "random_cluster", return_value=np.zeros_like(x)):
            with self.assertRaisesRegex(RuntimeError, "connected OP start"):
                LBH.layered_basin_hopping(p, cfg, seed=1)

    def test_discard_late_relaxation(self):
        # Advance a fake monotonic clock inside the second solve. No sleeps.
        now = [0.0]
        def relax(x):
            now[0] += 0.6
            return x
        problem = replace(problem_for("LJ"), local_optimizer_wrapper=relax)
        with patch.object(LBH, "perf_counter", side_effect=lambda: now[0]):
            result = LBH.layered_basin_hopping(problem, seed=1, max_runtime_s=1.0)
        self.assertEqual(result.summary["stop_reason"], "time")
        self.assertEqual(result.summary["evaluations"], 1)
        self.assertEqual(result.summary["attempts"], 0)
        self.assertEqual(result.best_iteration, 0)


class TestCooperation(unittest.TestCase):
    def check_restart_sequence(self, name):
        """A stalled walker should copy a donor once, then return to random starts."""
        problem = replace(problem_for(name), local_optimizer_wrapper=np.copy)
        defaults = lbh_defaults(problem, workers=2)
        team = replace(defaults.parallel, warmup_episodes=1)
        camp = LBH.BaseCamp(mp.get_context("spawn"), team, 6)
        donor = np.zeros((6, 3))
        donor[:, 0] = np.arange(6) * problem.characteristic_distance
        start = donor * 0.6
        energy = problem.potential.potential(donor)
        self.assertLess(energy, problem.potential.potential(start))
        camp.publish(0, 0, energy, donor)
        camp.expire(0)
        cfg = replace(defaults.search, global_patience=1, max_iter=3)
        # Freeze the perturbation so every proposal expires patience. This
        # exercises the walker's actual restart code without a scheduling race.
        with patch.object(LBH, "random_cluster", return_value=start), \
                patch.object(LBH, "perturb_vectorized", side_effect=lambda x, *args: x.copy()):
            result = LBH.layered_basin_hopping(
                problem, cfg, worker=1, seed=2, camp=camp, max_evaluations=5,
            )
        self.assertEqual(result.summary["adoptions"], 1)
        self.assertEqual(result.summary["random_restarts"], 1)
        self.assertEqual(result.summary["episodes"], 3)
        self.assertEqual(result.summary["attempts"], 3)
        self.assertEqual(result.summary["evaluations"], 5)  # two starts, three proposals
        np.testing.assert_array_equal(result.best_coords, donor)
        self.assertAlmostEqual(result.best_energy, energy, places=7)

    def test_lj_adoption_then_random_restart(self):
        self.check_restart_sequence("LJ")

    def test_op_adoption_then_random_restart(self):
        self.check_restart_sequence("OP")

    def check_policy(self, name, warmup, quota):
        policy = lbh_defaults(problem_for(name), workers=4).parallel
        camp = LBH.BaseCamp(mp.get_context("spawn"), policy, 6)
        coords = np.arange(18, dtype=float).reshape(6, 3)
        self.assertEqual(camp.publish(0, 0, -10., coords), 1)
        for worker in range(3):
            for _ in range(warmup):
                self.assertEqual(camp.expire(worker), (None, False))
        for _ in range(warmup - 1):
            self.assertEqual(camp.expire(3), (None, False))
        self.assertFalse(camp.snapshot()["warmup_complete"])
        first, opened = camp.expire(3)
        self.assertTrue(opened)
        self.assertEqual(first.donor, 0)
        self.assertEqual(first.remaining, quota - 1)
        first.coords[:] = 0
        np.testing.assert_array_equal(camp.snapshot()["best_coords"], coords)
        self.assertIsNone(camp.expire(3)[0])  # no second claim
        self.assertIsNone(camp.expire(0)[0])  # no self-adoption
        self.assertIsNotNone(camp.expire(1)[0])
        self.assertEqual(camp.expire(2)[0] is not None, quota == 3)
        self.assertEqual(camp.snapshot()["remaining"], 0)
        self.assertIsNone(camp.publish(1, 8, -10.000001, coords))
        self.assertEqual(camp.snapshot()["remaining"], 0)
        self.assertEqual(camp.publish(1, 9, -11., coords), 2)
        self.assertEqual(camp.snapshot()["remaining"], quota)
        self.assertEqual(camp.expire(3)[0].generation, 2)

    def test_lj_two_episodes_half_team(self):
        self.check_policy("LJ", warmup=2, quota=2)

    def test_op_one_episode_all_non_donors(self):
        self.check_policy("OP", warmup=1, quota=3)


class TestBenchmarkCoverage(unittest.TestCase):
    """Complement the original LJ sequential and OP parallel CLI checks."""

    def check_json(self, name, launcher, workers):
        argv = ["test", "--n-atoms", "6", "--nodes", "1", "--workers", str(workers),
                "--potential", name, "--budget-evals", "9", "--seed-offset", "3",
                "--target-energy", "-100", "--surface-beta", "3.25"]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(utilities, "BENCHMARKS_DIR", Path(tmp)), \
                patch.object(sys, "argv", argv):
            launcher.main()
            files = list(Path(tmp).rglob("*.json"))
            self.assertEqual(len(files), 1)
            data = json.loads(files[0].read_text())
        mode = "parallel" if workers > 1 else "sequential"
        self.assertEqual(data["method"], f"lbh_{name.lower()}_{mode}")
        self.assertEqual(data["total_evaluations"], 9)
        self.assertEqual(data["n_workers"], workers)
        self.assertEqual(data["seed"], 3)
        params = data["hyperparams"]
        self.assertEqual(params["surface"]["beta"], 3.25)
        self.assertEqual(params["schedule"]["seed_start"], 3 * workers)
        self.assertEqual(params["schedule"]["cooperative"], workers > 1)
        history = data["history"]
        self.assertTrue(history)
        self.assertAlmostEqual(history[-1]["energy"], data["final_energy"], places=7)
        self.assertEqual(history[-1]["evals"], data["evals_to_best"])
        self.assertEqual(history[-1]["elapsed_s"], data["time_to_best_s"])
        previous = (0, 0., math.inf)
        for row in history:
            ev, t, e = row["evals"], row["elapsed_s"], row["energy"]
            self.assertTrue(previous[0] < ev <= 9)
            self.assertTrue(previous[1] <= t <= data["runtime_s"])
            self.assertLess(e, previous[2])
            previous = ev, t, e

    def test_op_sequential_json(self):
        self.check_json("OP", bench_lbh, 1)

    def test_lj_parallel_json(self):
        self.check_json("LJ", bench_lbh_parallel, 2)

    def test_parallel_cli_requires_workers(self):
        with patch.object(sys, "argv", ["test", "--n-atoms", "6"]), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            bench_lbh_parallel.main()
        self.assertIn("--workers", err.getvalue())


if __name__ == "__main__":
    unittest.main()
