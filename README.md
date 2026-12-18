# CSE_Minor_Quasicrystals_HPC

Python codebase for simulating and finding global minimum energy geometries of atomic and quasicrystal clusters. Built with Numba acceleration and HPC parallelism in mind to run on the TU Delft DelftBlue supercomputer.

Developed for the Computational Science & Engineering minor at TU Delft (course TW3725TU – Final Minor Project, Part B).

## Code Structure
Following the PyPA `src`-layout standard (https://www.pypa.io/en/latest/specifications/):

### `src/main_code/`
Core simulation, potential evaluation, and optimization routines:

* **`potentials_calculations.py`**
  Pair potential and derivative factories (Lennard-Jones, tapered and raw Oscillating Pair potentials) in both standard NumPy and `@njit`-compiled variants, along with cluster total energy and gradient evaluation routines.
* **`classes.py`** *(formerly `atom_class.py`)*
  Defines the `Potential` wrappers (`LennardJones`, `OscillatingPair`, `RawOscillatingPair`) and the unified `Optimizer` interface that integrates all local and global optimization algorithms and handles highscore logging.
* **`local_optimizers/fire.py`**
  Implements the Fast Inertial Relaxation Engine (FIRE) algorithm with Velocity Verlet integration for local energy minimization.
  *Reference:* https://link.aps.org/doi/10.1103/PhysRevLett.97.170201
* **`local_optimizers/bfgs.py`**
  Implements full-memory BFGS and Limited-Memory BFGS (L-BFGS) with Armijo backtracking and quadratic interpolation line search, plus a pure-`@njit` `lbfgs_njit` implementation for fast inner-loop quenching.
  *References:* https://doi.org/10.1093/imamat/6.3.222, https://doi.org/10.1093/comjnl/13.3.317, https://doi.org/10.1090/s0025-5718-1970-0258249-6, https://doi.org/10.1090/S0025-5718-1970-0274029-X
* **`global_optimizers/basin_hopping_library/`**
  Implements standard Basin-Hopping with Metropolis acceptance (`basin_hopping.py`), local structural feature extraction (`feature_extraction.py`), and ML-assisted perturbation candidate selection using Random Forests (`rf_assisted_bh.py`) and XGBoost (`xgb_assisted_bh.py`).
* **`global_optimizers/genetic_algorithm.py`**
  Implements a modular Genetic Algorithm featuring truncation selection, cut-and-splice crossover, random displacement mutation, elitism, and local relaxation of offspring.
* **`global_optimizers/parallel_tempering.py` & `parallel_tempering_numba.py`**
  Implements Replica Exchange (Parallel Tempering) Monte Carlo with adaptive MC step sizes and temperature ladder updates (Robbins–Monro equal-acceptance and Katzgraber–Trebst–Huse–Troyer feedback), plus periodic `@njit` L-BFGS quenching in the Numba version.
  *Reference:* https://doi.org/10.48550/arXiv.cond-mat/0602085
* **`global_optimizers/simulated_annealing.py`**
  Implements Simulated Annealing with geometric cooling inside a confining sphere, adaptive step sizes, and final local minimization.

### `src/benchmarking/`
Scripts and Slurm job configurations for comparing global optimizer convergence rates, success ratios against known minima, and parallel scaling across cluster sizes on DelftBlue.

### `tests/`
`pytest` suite covering potentials, gradients, local minimizers, global optimizers, and database utilities. All tests should pass before opening a pull request.

### `data/`
* **`data_handling.py`**
  Thread- and process-safe record keeping (`highscores`) using file locks and deferred interrupt handling to store best geometries (`.npy`) and chronological/per-$N$ logs per potential and method.
* **`LJ_data_wales/`**
  Reference global minimum Lennard-Jones geometries ($N \le 150$) from the Cambridge Cluster Database (Wales et al.).
* **`records/`**
  Stored optimization runs, best-known cluster coordinates, and benchmark outputs organized by potential and parameter set.





