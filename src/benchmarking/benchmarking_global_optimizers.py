import json
import sys
import time
import warnings
from collections.abc import Callable
import numpy as np
from src.main_code.classes import Potential
from src.main_code.local_optimizers.bfgs import lbfgs_njit
from data.data_handling import BENCHMARKS_DIR, log_benchmark_run


def load_benchmarks(
    potential_str: str | None = None,
    potential_parameters: tuple | list | None = None,
    n_atoms: int | None = None,
    method_str: str | None = None,
    local_optimizer_str: str | None = None,
    budget_type: str | None = None,
    budget_limit: float | int | None = None,
) -> list[dict]:
    """Loads matching JSON benchmark records into a list of dicts ready for plotting or pandas."""
    if not BENCHMARKS_DIR.exists():
        return []

    target_params = [float(p) for p in potential_parameters] if potential_parameters is not None else None
    records = []

    for path in BENCHMARKS_DIR.rglob("*.json"):
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if potential_str is not None and rec["potential"] != potential_str.upper():
            continue
        if target_params is not None and rec["potential_parameters"] != target_params:
            continue
        if n_atoms is not None and rec["n_atoms"] != n_atoms:
            continue
        if method_str is not None and rec["method"] != method_str.lower():
            continue
        if local_optimizer_str is not None and rec["local_optimizer"].lower() != local_optimizer_str.lower():
            continue
        if budget_type is not None and rec["budget_type"] != budget_type:
            continue
        if budget_limit is not None and not np.isclose(rec["budget_limit"], float(budget_limit)):
            continue
        records.append(rec)
    return records


class BenchmarkRun:
    """Context manager that handles JIT warmup, times a global optimization run,
    collects in-memory improvements via .record(), and writes the JSON benchmark file on exit."""

    def __init__(
        self,
        method_str: str,
        local_optimizer: str | Callable,
        potential: Potential,
        n_atoms: int,
        budget_type: str,
        budget_limit: float | int,
        seed: int | None = None,
        n_workers: int = 1,
        n_nodes: int = 1,
        target_energy: float | None = None,
        hyperparams: dict | None = None,
    ):
        local_opt_name = local_optimizer.__name__ if callable(local_optimizer) else str(local_optimizer)

        self.meta = dict(
            method_str=method_str,
            local_optimizer_str=local_opt_name,
            potential_str=potential.potential_str,
            potential_parameters=potential.potential_parameters,
            budget_type=budget_type,
            budget_limit=budget_limit,
            seed=seed,
            n_workers=n_workers,
            n_nodes=n_nodes,
            target_energy=target_energy,
            hyperparams=hyperparams,
        )
        self.t0: float = 0.0
        self.history: list[tuple[float, int, float]] = []
        self.best_coords: np.ndarray | None = None
        self.best_energy: float = np.inf
        self.total_evaluations: int = 0
        self.potential = potential
        self.evals = None

    def __enter__(self) -> "BenchmarkRun":
        # 1. Warm up Numba JIT kernels using float64 (matching real cluster dtypes) BEFORE starting timer
        if self.meta["local_optimizer_str"].lower() in ("lbfgs_njit", "bfgs_njit"):
            dummy_coords = np.array(
                [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5]],
                dtype=np.float64,
            )
            lbfgs_njit(
                dummy_coords,
                self.potential.potential_derivative_njit,
                self.potential.potential_func_njit,
                max_iter=2,
            )

        # 2. Synchronize MPI ranks after warmup so Rank 0 doesn't count worker compile time
        if "mpi4py" in sys.modules:
            from mpi4py import MPI
            if MPI.COMM_WORLD.Get_size() > 1:
                MPI.COMM_WORLD.Barrier()

        self.t0 = time.perf_counter()
        return self

    def track_record(
        self,
        evals: int | None = None,
        energy: float | None = None,
        coords: np.ndarray | None = None,
    ) -> None:
        """Called mid-run by the optimizer at each iteration. Automatically increments
        an internal counter if `evals` is None and evaluates `energy` from `coords` if needed."""
        if energy is None and coords is None:
            raise ValueError("track_record requires at least one of `energy` or `coords`.")

        if evals is None:
            self.evals = 1 if self.evals is None else self.evals + 1
            evals = self.evals

        evals_i = int(evals)
        self.total_evaluations = max(self.total_evaluations, evals_i)

        if energy is None:
            energy = self.potential.potential(coords)

        if float(energy) < self.best_energy:
            self.record(evals_i, float(energy), coords)

    def record(self, evals: int, energy: float, coords: np.ndarray | None = None) -> None:
        """Called mid-run by the optimizer whenever a new best energy is found."""
        energy_f = float(energy)
        evals_i = int(evals)
        self.history.append((time.perf_counter() - self.t0, evals_i, energy_f))
        self.total_evaluations = max(self.total_evaluations, evals_i)

        if energy_f < self.best_energy:
            self.best_energy = energy_f
            if coords is not None:
                self.best_coords = np.array(coords, dtype=np.float64, copy=True)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            return

        if "mpi4py" in sys.modules:
            from mpi4py import MPI
            is_root = MPI.COMM_WORLD.Get_rank() == 0
        else:
            is_root = True

        if not is_root:
            return

        if self.best_coords is None:
            warnings.warn(
                f"BenchmarkRun for '{self.meta['method_str']}' exited without best_coords set; skipping save.",
                RuntimeWarning,
            )
            return

        if self.best_coords.shape[0] != self.n_atoms:
            raise ValueError(
                f"BenchmarkRun expected {self.n_atoms} atoms, got {self.best_coords.shape[0]}."
            )

        if self.evals is not None:
            self.total_evaluations = max(self.total_evaluations, self.evals)

        runtime_s = time.perf_counter() - self.t0
        log_benchmark_run(
            coords=self.best_coords,
            runtime_s=runtime_s,
            total_evaluations=self.total_evaluations,
            history=self.history,
            **self.meta,
        )