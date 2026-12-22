"""Small integration checks. All benchmark results go to a temporary directory."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.benchmarking.run_benchmarks import bench_lbh, bench_lbh_parallel
from src.benchmarking import benchmark_utilities as utilities


class TestLBHBenchmarks(unittest.TestCase):
    def run_cli(self, launcher, *args):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(utilities, "BENCHMARKS_DIR", Path(tmp)), \
                patch.object(sys, "argv", ["test", "--n-atoms", "6", "--nodes", "1",
                                           "--target-energy", "-100", *args]):
            launcher.main()
            files = list(Path(tmp).rglob("*.json"))
            self.assertEqual(len(files), 1)
            data = json.loads(files[0].read_text())
            history = data["history"]
            self.assertTrue(history)
            self.assertAlmostEqual(history[-1]["energy"], data["final_energy"], places=7)
            self.assertLessEqual(history[-1]["evals"], data["total_evaluations"])
            for left, right in zip(history, history[1:]):
                self.assertLess(left["evals"], right["evals"])
                self.assertGreater(left["energy"], right["energy"])
                self.assertLessEqual(left["elapsed_s"], right["elapsed_s"])
            return data

    def test_sequential(self):
        data = self.run_cli(bench_lbh, "--potential", "LJ", "--budget-evals", "6")
        self.assertEqual(data["total_evaluations"], 6)
        self.assertEqual(data["method"], "lbh_lj_sequential")

    def test_parallel(self):
        data = self.run_cli(bench_lbh_parallel, "--potential", "OP", "--workers", "2",
                            "--budget-evals", "11", "--seed-offset", "7")
        self.assertEqual(data["method"], "lbh_op_parallel")
        self.assertEqual(data["n_workers"], 2)
        self.assertEqual(data["total_evaluations"], 11)
        self.assertEqual(data["seed"], 7)
        self.assertTrue(data["hyperparams"]["schedule"]["cooperative"])

    def test_deadline(self):
        data = self.run_cli(bench_lbh, "--potential", "LJ", "--budget-s", "0.5")
        self.assertLessEqual(data["time_to_best_s"], 0.5)
        self.assertGreaterEqual(data["runtime_s"], 0.5)


if __name__ == "__main__":
    unittest.main()
