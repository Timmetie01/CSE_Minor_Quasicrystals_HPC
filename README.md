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
Implements standard and XGBoost-assisted Basin Hopping with
Metropolis acceptance and stagnation-based random restarts.

* **`config.py`** — Configuration classes for the physical problem,
  basin-hopping parameters and ML-assisted candidate selection.
* **`basin_hopping.py`** — Standard basin-hopping optimisation,
  supervised training-data generation, shared databank management
  and performance benchmarking.
* **`feature_extraction.py`** — Random cluster generation,
  single-atom perturbations and structural and energetic
  feature extraction.
* **`ml_assisted_bh.py`** — XGBoost-assisted perturbation selection,
  generalised classifier training, model analysis and performance
  benchmarking.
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




## Basin Hopping and ML-Assisted Basin Hopping

The basin-hopping implementation supports both standard random
perturbations and XGBoost-assisted perturbation selection.

Both algorithms use local relaxation, Metropolis acceptance and
stagnation-based random restarts to explore the potential energy
landscape.

The ML-assisted implementation predicts whether a proposed perturbation
will lead to a lower-energy basin following local optimisation.

### Configuration

Three configuration classes control the implementation:

| Configuration | Purpose |
|---|---|
| `ProblemConfig` | Physical potential, cluster size, structural parameters and local optimiser |
| `BHConfig` | Metropolis acceptance, perturbation magnitude, iteration budget and restart patience |
| `MLConfig` | Candidate-pool size, selection strategy, training cluster count and databank recording |

The default production parameters are:

| Parameter | Default |
|---|---:|
| `beta` | 1.0 |
| `delta` | 3.5 |
| `max_iter` | 5000 |
| `restart_patience` | 100 |
| `n_pert_candidates` | 80 |
| `n_training_clusters` | 10 |
| `selection_strategy` | `"hybrid"` |
| `half_life` | 5.0 |
| `record_databank` (ML-BH) | `True` |

The half-life parameter is supplied during generalised model training,
rather than during optimisation.

### Standard Basin Hopping

Standard basin hopping can be accessed through the unified
`Optimizer` interface.

```python
from src.main_code.classes import Optimizer, LennardJones

optimizer = Optimizer(LennardJones())

coords = optimizer.basin_hopping(
    N_atoms=60,
    local_optimizer="lbfgs_njit",
)
```

All `BHConfig` parameters can be overridden through keyword arguments.

Ordinary standard basin-hopping runs do not generate or save
supervised training observations.

### ML-Assisted Basin Hopping

ML-assisted basin hopping uses a fitted binary XGBoost classifier
to predict the probability that a perturbation will produce an
improvement over the current basin.

Three candidate-selection strategies are available:

| Strategy | Description |
|---|---|
| `probabilistic` | Generate a fresh candidate pool each iteration and select proportionally to predicted success probabilities. |
| `greedy` | Select the candidate with the highest predicted success probability. |
| `hybrid` | Select probabilistically from a fresh pool and greedily from remaining candidates following rejection. |

The greedy and hybrid strategies retain unused candidates following
rejection and regenerate the pool following acceptance, a random
restart or pool exhaustion.

### Training Databank

The generalised XGBoost classifier is trained using previously
recorded basin-hopping trajectories.

Training observations are organised by potential type and cluster size:

```text
basin_hopping_data/
└── xgboost_basin_hopping/
    ├── LJ/
    │   ├── databank/
    │   │   ├── LJ40/
    │   │   │   ├── run_standard_<id>.csv
    │   │   │   └── run_<id>.csv
    │   │   ├── LJ41/
    │   │   └── ...
    │   ├── data_generation/
    │   └── benchmarks/
    └── OP/
        ├── databank/
        ├── data_generation/
        └── benchmarks/
```

Each trajectory contains labelled perturbation features, realised
energy changes, acceptance decisions and configuration metadata.

A successful perturbation is defined as one that reduces the energy
of the current basin by more than `1e-5`, regardless of whether it
improves the global best-known energy.

The production Lennard-Jones feature schema contains eight features.
The oscillating pair potential uses a separate production schema
containing twenty features.

Completed standard and ML-assisted trajectories share the same
potential-specific databank schema.

Interrupted ML-assisted trajectories are stored separately and
excluded from model training.


#### Obtaining the Initial Databank

Training databanks are excluded from Git version control due to
their size. Versioned snapshots are distributed separately through
[GitHub Releases](https://github.com/Timmetie01/CSE_Minor_Quasicrystals_HPC/releases).

To initialise the databank:


1. Navigate to the repository's [GitHub Releases page](https://github.com/Timmetie01/CSE_Minor_Quasicrystals_HPC/releases).

2. Locate the `databank-v1` release and download
   `LJ_databank_v1.tar.gz` from the **Assets** section.

3. Move the downloaded archive into your local
   `CSE_Minor_Quasicrystals_HPC/` directory (the same directory
   containing `README.md`, `pyproject.toml` and `src/`).

4. Open a terminal in the repository root. If your terminal is
   already open elsewhere within the repository, navigate to
   the root using:

   ```bash
   cd "$(git rev-parse --show-toplevel)"
   ```

5. Extract the archive:

   ```bash
   tar -xzf LJ_databank_v1.tar.gz
   ```

6. Verify that the training datasets are located in:

   ```text
   basin_hopping_data/xgboost_basin_hopping/LJ/databank/
   ```

7. Once extraction is complete, the downloaded `.tar.gz` archive
   can be deleted.

The training databank is now ready for use. No additional configuration,
manual file relocation or training-data generation is required.

The archive preserves the required directory structure:

```text
basin_hopping_data/
└── xgboost_basin_hopping/
    └── LJ/
        └── databank/
            ├── LJ40/
            ├── LJ41/
            └── ...
```

Once extracted, the training data are automatically discovered by
the generalised model training function.

New observations generated through `generate_data()` and eligible
ML-assisted BH runs are saved directly to the local databank.

Local databanks evolve independently and are not automatically
synchronised between contributors. For reproducible benchmarking,
contributors should use the same versioned databank snapshot.

Alternatively, the databank can be populated from scratch using
the training-data generation procedure described below.


#### Path Resolution

The training databank is resolved using an absolute path constructed
relative to the location of `basin_hopping.py`, independently of the
current working directory.

Both standard BH data generation and ML-assisted BH use the same
shared databank path resolver, ensuring that all training observations
are saved to and retrieved from the correct repository directory.

The databank remains located at:

`basin_hopping_data/xgboost_basin_hopping/<potential>/databank/`

Benchmark results, data-generation summaries and plots remain
relative to the current working directory.

It is therefore recommended to execute experiments from the
repository root to maintain a consistent output directory structure.

### Training-Data Generation

The `generate_data()` function deliberately generates independent
labelled standard basin-hopping trajectories.

For reproducible data generation, independent initial-cluster and
trajectory seeds are derived from a master seed.

The following example generates training observations for cluster
sizes LJ40 to LJ49 using two trajectories of 2500 iterations per size.

```python
from src.main_code.classes import Optimizer, LennardJones

from src.main_code.global_optimizers.basin_hopping_library.config import (
    ProblemConfig,
    BHConfig,
)

from src.main_code.global_optimizers.basin_hopping_library.basin_hopping import (
    generate_data,
)

potential = LennardJones()
optimizer = Optimizer(potential)

def local_optimizer(coords):
    return optimizer.LBFGS_njit(coords)[0]

bh_config = BHConfig(
    beta=1.0,
    delta=3.5,
    max_iter=2500,
    restart_patience=100,
)

for n_atoms in range(40, 50):

    problem_config = ProblemConfig(
        n_atoms=n_atoms,
        potential=potential,
        local_optimizer_wrapper=local_optimizer,
    )

    generate_data(
        problem_config=problem_config,
        bh_config=bh_config,
        n_bh_runs=2,
        master_seed=42,
    )
```

This produces 50,000 labelled observations upon successful completion.

The observations are saved directly to the production databank.
Experiment metadata and trajectory summaries are saved separately:

```text
data_generation/
└── LJ40/
    └── <experiment_id>/
        ├── metadata.json
        └── summary.csv
```

The metadata records the experimental configuration and seed policy.
The summary records individual trajectory outcomes and corresponding
databank file paths.

The `data_generation/` directory does not contain a duplicate of the
training observations.

Repeated generation of an existing deterministically identified
trajectory is rejected to prevent duplication.

### Generalised Model Training

A generalised classifier is trained using observations from smaller
clusters with the same physical potential and parameters.

The largest available smaller cluster sizes are selected, subject to
the `n_training_clusters` limit. All eligible observations from these
selected cluster sizes are included.

Aggregate cluster weights decrease exponentially with cluster-size
distance. The half-life determines the rate of decay.

For example, with a half-life of five atoms, a cluster five atoms
smaller than another receives half its aggregate training weight.

The aggregate weight assigned to each cluster is distributed across
its observations. Individual observation weights are then normalised
to have mean one.

```python
from xgboost import XGBClassifier
from src.main_code.classes import Optimizer, LennardJones

optimizer = Optimizer(LennardJones())

model, X_train, y_train = optimizer.train_generalised_model(
    N_atoms=60,
    model=XGBClassifier(random_state=42),
    n_training_clusters=10,
    half_life=5.0,
)
```

The physical potential is inherited from the `Optimizer` instance.

The training procedure returns the fitted classifier, training
features and binary success labels.

Training and optimisation remain separate operations, allowing the
same fitted model to be reused across multiple optimisation runs.

The supplied XGBoost classifier controls its own hyperparameters.

### Running ML-Assisted Basin Hopping

After training, the fitted model can be passed directly to the
ML-assisted optimiser.

```python
coords = optimizer.ml_basin_hopping(
    N_atoms=60,
    model=model,
    local_optimizer="lbfgs_njit",
    n_pert_candidates=80,
    selection_strategy="hybrid",
    max_iter=5000,
    record_databank=True,
)
```

Eligible production runs automatically contribute their labelled
observations to the corresponding databank.

These observations become available for subsequent generalised
model training on larger clusters.

To disable databank recording:

```python
coords = optimizer.ml_basin_hopping(
    N_atoms=60,
    model=model,
    record_databank=False,
)
```

Databank recording and highscore logging are independent.
Setting `log_info=None` disables highscore logging, not databank
recording.

### Recording Policy

| Function | Saves training observations |
|---|---|
| `basin_hopping_opt()` | No |
| `bh_rec_std_clusters()` | No |
| `bh_data_creation()` | No; returns observations to the caller |
| `generate_data()` | Yes |
| `ml_basin_hopping_opt()` | Yes, for eligible runs by default |
| `ml_bh_rec_std_clusters()` | Yes, for eligible runs by default |
| `benchmark_bh()` | No |
| `benchmark_ml_bh()` | No |

### Physical and Algorithmic Compatibility

Training observations and fitted production models are validated
against the configured potential type, physical potential parameters
and ordered production feature schema.

Separate databanks are maintained for Lennard-Jones (LJ) and
oscillating pair (OP) potentials.

Do not mix trajectories generated using incompatible physical
potential parameters within the same cluster-specific databank.

The local optimiser is currently not included in the databank
provenance checks. For consistent training and optimisation
outcomes, use the same local optimisation algorithm and settings
throughout production experiments.

### Performance Benchmarking

Dedicated benchmarking functions compare independent standard
and ML-assisted basin-hopping trajectories.

Both algorithms terminate upon reaching the reference energy
within tolerance or exhausting the maximum iteration budget.

```python
from src.main_code.global_optimizers.basin_hopping_library.config import (
    ProblemConfig,
    BHConfig,
    MLConfig,
)

from src.main_code.global_optimizers.basin_hopping_library.basin_hopping import (
    benchmark_bh,
)

from src.main_code.global_optimizers.basin_hopping_library.ml_assisted_bh import (
    benchmark_ml_bh,
)

def local_optimizer(coords):
    return optimizer.LBFGS_njit(coords)[0]

problem_config = ProblemConfig(
    n_atoms=60,
    potential=optimizer.potential,
    local_optimizer_wrapper=local_optimizer,
)

bh_config = BHConfig()

ml_config = MLConfig(
    record_databank=False,
)

# Standard BH benchmark
standard_results = benchmark_bh(
    problem_config=problem_config,
    bh_config=bh_config,
    n_runs=10,
)

# ML-assisted BH benchmark
ml_results, ml_summary = benchmark_ml_bh(
    problem_config=problem_config,
    bh_config=bh_config,
    ml_config=ml_config,
    model=model,
    n_runs=10,
    half_life=5.0,
)
```

The benchmark uses a common deterministic seed policy to support
paired comparisons across algorithms.

Databank recording must remain disabled during controlled
benchmarking to avoid modifying training data.

Reported performance metrics include:

- Success rate.
- Mean and median runtime.
- Mean and median iteration count.
- Acceptance rate.
- Estimated runtime per successful optimisation.
- Estimated iterations per successful optimisation.

Estimated runtime and iterations per success include the
computational cost of unsuccessful trajectories.

Model training, initial cluster generation and final output I/O
are excluded from the measured optimisation runtime.

For OP benchmarking, an explicit reference energy corresponding
to the configured physical potential must be provided.

Benchmark outputs include experiment metadata, individual
trajectory results, aggregate summaries and runtime histograms.


