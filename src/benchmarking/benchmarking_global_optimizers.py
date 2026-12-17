import sys
import time
import warnings
from collections.abc import Callable
import numpy as np
from src.main_code.classes import Potential
from src.main_code.local_optimizers.bfgs import lbfgs_njit
from src.benchmarking.benchmark_utilities import log_benchmark_run, detect_hardware_and_partition


class BenchmarkRun:
    """
    Context manager for JIT warmup, timing a global optimization run,
    collecting in-memory improvements via `record` or `track_record`,
    and writes a self-contained JSON benchmark file on exit.

    In MPI environments (when ``mpi4py`` is imported and ``COMM_WORLD`` has
    multiple ranks), all ranks participate in JIT warmup and synchronize at an
    MPI barrier before timing begins, while only Rank 0 writes the output JSON
    file upon exit.

    :ivar dict meta: Metadata dictionary forwarded to :func:`log_benchmark_run`.
    :ivar int n_atoms: Expected number of atoms in the cluster.
    :ivar float t0: High-resolution start timestamp from :func:`time.perf_counter`.
    :ivar list[tuple[float, int, float]] history: Time-ordered log of improvements
        recorded as ``(elapsed_seconds, evaluations, best_energy)`` tuples.
    :ivar np.ndarray | None best_coords: Coordinates of the lowest-energy cluster
        recorded so far, shape ``(n_atoms, 3)``.
    :ivar float best_energy: Lowest potential energy observed during the run.
    :ivar int total_evaluations: Highest evaluation/iteration count observed.
    :ivar Potential potential: Potential energy surface instance being optimized.
    :ivar int | None evals: Internal auto-incremented evaluation counter used when
        :meth:`track_record` is called with ``evals=None``.
    :ivar Callable[[], None] | None warmup_fn: Optional extra JIT warmup callable
        executed inside :meth:`__enter__` prior to starting the timer.
    """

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
        warmup_fn: Callable[[], None] | None = None,
        partition: str | None = None,
        hardware: str | None = None,
        ):
        """
        Initialize a benchmark run configuration.

        :param str method_str: Identifier of the global optimization method
            (e.g., ``"gen_alg_parallelized"``, ``"basin_hopping"``).
        :param str | Callable local_optimizer: Local relaxation callable or its
            string name (e.g., ``lbfgs_njit``, ``"BFGS"``, ``"FIRE"``).
        :param Potential potential: Potential energy surface object used for
            energy/gradient evaluations and JIT warmup.
        :param int n_atoms: Number of atoms in the target cluster (must be >= 2).
        :param str budget_type: Stopping criterion type,  ``"time"`` or
            ``"evals"``.
        :param float | int budget_limit: Numerical budget cap corresponding to
            ``budget_type`` (seconds for ``"time"``, count for ``"evals"``).
        :param int | None seed: Random seed used to initialize the trial, or
            ``None`` if unseeded.
        :param int n_workers: Number of parallel worker processes/ranks used
            during the optimization run.
        :param int n_nodes: Number of compute nodes allocated to the run.
        :param float | None target_energy: Known global minimum energy for gap
            and solve-rate metrics; auto-populated for standard LJ if ``None``.
        :param dict | None hyperparams: Dictionary of optimizer-specific
            hyperparameters to store alongside the benchmark metrics.
        :param Callable[[], None] | None warmup_fn: Optional zero-argument
            callable executed in :meth:`__enter__` to trigger Numba compilation
            of optimizer-specific kernels before timing starts.
        """
        local_opt_name = local_optimizer.__name__ if callable(local_optimizer) else str(local_optimizer)

        if budget_type not in {"time", "evals"}:
            raise ValueError(f'''Budget type should be either "time" or "evals", was {budget_type}.''')

        self.meta = dict(
            method_str=method_str,
            local_optimizer_str=local_opt_name,
            potential=potential,
            budget_type=budget_type,
            budget_limit=budget_limit,
            seed=seed,
            n_workers=n_workers,
            n_nodes=n_nodes,
            target_energy=target_energy,
            hyperparams=hyperparams,
        )
        self.n_atoms: int = int(n_atoms)
        self.t0: float = 0.0
        self.history: list[tuple[float, int, float]] = []
        self.best_coords: np.ndarray | None = None
        self.best_energy: float = np.inf
        self.total_evaluations: int = 0
        self.potential = potential
        self.evals: int | None = None
        self.warmup_fn = warmup_fn
        detected_partition, detected_hardware = detect_hardware_and_partition()
        self.partition = partition if partition is not None else detected_partition
        self.hardware = hardware if hardware is not None else detected_hardware

    def __enter__(self) -> "BenchmarkRun":
        """
        Warm up Numba JIT kernels, synchronize MPI ranks, and start the timer.

        If ``local_optimizer`` is ``lbfgs_njit`` or ``bfgs_njit``, runs a short
        2-step relaxation on a 4-atom ``float64`` dummy cluster so compilation
        overhead is excluded from ``runtime_s``. Executes :attr:`warmup_fn` if
        provided, then calls ``MPI.COMM_WORLD.Barrier()`` when running under MPI.

        :returns: The active :class:`BenchmarkRun` instance.
        :rtype: BenchmarkRun
        """
        # 1. Warm up Numba JIT kernels using float64 BEFORE starting timer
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

        if self.warmup_fn is not None:
            self.warmup_fn()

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
        """
        Monitor an optimizer iteration and log it only if a new minimum is found.

        Intended for optimizers that do not explicitly track whether the current
        candidate improved upon the global best-so-far energy.

        :param int | None evals: Cumulative evaluation or iteration count. If
            ``None``, an internal call counter is incremented automatically.
        :param float | None energy: Potential energy of ``coords``. If ``None``,
            the energy is computed via ``self.potential.potential(coords)``.
        :param np.ndarray | None coords: Atomic coordinates of shape ``(n_atoms, 3)``
            corresponding to ``energy``. Stored (by copy) if ``energy`` improves
            upon :attr:`best_energy`.
        :raises ValueError: If both ``energy`` and ``coords`` are ``None``.
        """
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
        """
        Unconditionally append a new best-energy milestone to the convergence history.

        Use this directly when the optimizer already detects new global-best
        improvements to avoid redundant energy checks.

        :param int evals: Cumulative evaluation or iteration count at which the
            improvement occurred.
        :param float energy: New lowest potential energy discovered.
        :param np.ndarray | None coords: Optional atomic coordinates of shape
            ``(n_atoms, 3)`` to snapshot as :attr:`best_coords`.
        """
        energy_f = float(energy)
        evals_i = int(evals)
        self.history.append((time.perf_counter() - self.t0, evals_i, energy_f))
        self.total_evaluations = max(self.total_evaluations, evals_i)

        if energy_f < self.best_energy:
            self.best_energy = energy_f
            if coords is not None:
                self.best_coords = np.array(coords, dtype=np.float64, copy=True)

    def set_result(self, best_coords: np.ndarray, total_evaluations: int | None = None) -> None:
        """
        Supply the final best atomic configuration (and optional evaluation total)
        at the end of an optimization run.

        Useful when mid-run calls to :meth:`record` omitted ``coords`` to avoid
        copying arrays during tight inner loops.

        :param np.ndarray best_coords: Final lowest-energy cluster coordinates of
            shape ``(n_atoms, 3)``.
        :param int | None total_evaluations: Final cumulative evaluation count if
            higher than values previously passed to :meth:`record`.
        """
        self.best_coords = np.asarray(best_coords, dtype=np.float64)
        if total_evaluations is not None:
            self.total_evaluations = max(self.total_evaluations, int(total_evaluations))

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """
        Stop the timer and write the benchmark JSON record on Rank 0.

        Skips saving if an unhandled exception occurred inside the ``with`` block,
        if the current process is a non-root MPI worker rank, or if
        :attr:`best_coords` was never populated.

        :param type | None exc_type: Exception class if raised inside the block.
        :param BaseException | None exc_val: Exception instance if raised.
        :param TracebackType | None exc_tb: Traceback if an exception was raised.
        :raises ValueError: If ``best_coords.shape[0]`` does not match :attr:`n_atoms`.
        """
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