# Layered basin hopping · documented V38

## Update an existing V38 installation

Extract the archive into your project root so you have `LBH_V38_documented/` next to `src/`. From that root, in your project environment, run

```bash
python LBH_V38_documented/update_docs.py --preview
python LBH_V38_documented/update_docs.py
python -m src.main_code.global_optimizers.basin_hopping_library.lbh.check_config
```

The updater only replaces Python files that match the original V38 archive exactly. It checks executable syntax before writing and saves the previous files under `.lbh_backups/docs_TIMESTAMP/src/`. To revert, copy that backup's source files back to their project-relative locations. If you see `SKIP local differences`, your copy stays untouched. Open the corresponding file in the extracted folder alongside your edited file to compare the documentation. A missing file is also skipped. Presets, data and results remain untouched.

**Use the updater if you already have V38.** The full installer below is for a fresh installation. It can replace edited files. Neither command starts an optimisation.

## Choose a workflow

| Goal | Entry point | Output |
|---|---|---|
| Lean sequential run | `LBH.layered_basin_hopping` with no directory | LBHResult in memory |
| Trace one walker | Same function with a new directory | Result, proposal CSV, history, best coordinates and optional trace arrays |
| Run a full experiment | `lbh.benchmark` or `parallel_LBH.parallel_layered_basin_hopping` | Independent runs, summary tables, ZIP and Excel input |
| Rebuild summary tables | `python -m src.main_code.global_optimizers.basin_hopping_library.lbh.analysis PATH_TO_CAMPAIGN` | Updated reports and bundle |
| Rebuild Excel input | `python -m src.main_code.global_optimizers.basin_hopping_library.lbh.excel_export PATH_TO_CAMPAIGN` | Replaced excel_input.csv |

Use the original campaign directory for re-export. The compact analysis ZIP excludes raw traces.

### Lean example

```python
from src.main_code.classes import LennardJones
from src.main_code.global_optimizers.basin_hopping_library.config import LBHConfig, ProblemConfig
from src.main_code.global_optimizers.basin_hopping_library.LBH import layered_basin_hopping

problem = ProblemConfig(n_atoms=75, potential=LennardJones())
result = layered_basin_hopping(
    problem, LBHConfig(max_iter=50_000), seed=7_530_001,
    target=-397.492331, stop_at_target=True,
)
print(result.best_energy, result.best_iteration)
print(result.summary["first_target"])
```

This example starts a real optimisation when executed. It keeps coordinates and diagnostics in memory. The parallel API always writes campaign files.

## How to read one iteration

1. **Select the atom indices.** In this preset a neighbour has distance strictly below 1.4. Atoms with fewer than nine neighbours are surface atoms. Of the remainder, atoms within 1.3 of the geometric centre form the core. The rest are intermediate.
2. **Propose a move.** Each atom in the active layer receives an independent length and direction. Inactive atoms remain fixed until relaxation. The magnitude distribution uses two shape parameters. Its second shape parameter and the Metropolis inverse temperature have separate roles.
3. **Relax the entire cluster.** The local optimiser may move any atom. The energy comparison uses the relaxed candidate and the current accepted state. Positive changes have acceptance probability exp(−β ΔE) under standard Metropolis. Setting accept_neutral=False rejects |ΔE| ≤ 1e-5 first.
4. **Update the accepted state.** After acceptance the walker recalculates membership. A rejection preserves the current structure. The historical best keeps the lowest energy seen across all restarts.
5. **Update patience.** A phase is one layer visit. For a visit starting with 22 intermediate atoms and multiplier 2, the allowance is 44 attempts without a meaningful phase record. The allowance stays fixed until the next visit. An episode spans the search from one start until a restart or termination. Global patience counts attempts since the last meaningful episode record. An episode can last longer than 2,000 proposals.
6. **Choose the next action.** The target stopping rule or budget takes precedence. Otherwise exhausted global patience triggers a fresh start. An empty or stagnant layer advances the cycle. The walker skips empty layers.

## Read the results

| Question | Where to look |
|---|---|
| How many walkers hit the target? | campaign_analysis.json → successes and completed. A walker counts once. |
| When was the target first reached? | runs.csv → first_target_iteration and first_target_seconds. Blank means no hit. |
| How long after a restart? | excel_input.csv → episode_age where episode_first_target is 1. |
| Which layer proposed a move? | layer and n_perturbed_atoms reflect membership before the move. |
| Did the proposal change the accepted state? | Compare candidate_energy with energy_after and check accepted. |
| Which steps count toward the budget? | Filter is_proposal to 1. Start events can share an iteration number with a proposal. |
| How far did the cluster move? | candidate_relaxed_rmsd includes rejected trials. accepted_relaxed_rmsd is zero on rejection. Rigid alignment keeps atom identities fixed. |
| How often were uphill moves accepted? | Divide accepted_uphill by uphill in by_layer.csv. Use either ALL or per-run rows to avoid double counting. |
| Where did time go? | runs.csv contains per-worker timings. campaign_runtime.json records elapsed parallel search time. |

## Fresh installation on macOS

Extract the ZIP into Downloads. Open Terminal at your repository root with the icosahedral environment active.

```bash
python ~/Downloads/LBH_V38_documented/install_lbh.py
python -m src.main_code.global_optimizers.basin_hopping_library.lbh.check_config
python -m src.main_code.global_optimizers.basin_hopping_library.lbh.benchmark --dry-run
```

Add `--preview` to the installer command to see proposed changes first. Existing files that change are copied to a timestamped directory under `.lbh_backups` in the project. To revert, restore that backup's `src` tree and remove the new files listed in its `added.txt`. A repeat installation can overwrite your edits to benchmark.py. Keep your experiments in version control.

## Change experiments

Edit **experiment()** near the top of `src/main_code/global_optimizers/basin_hopping_library/lbh/benchmark.py`. Change only the values you need. The defaults are the recorded V38 run with core radius 1.3, coordination threshold 9, global patience 2,000, layer multipliers 1/2/1, betas 2/1.2/1, standard Metropolis, seeds 7530001 through 7530006, and six independent walkers with 50,000 proposals each. Each worker continues after its first target hit.

- To modify one distribution, add its fields to the corresponding replace call, e.g. `surface=replace(base.surface, beta=1.8, magnitude_lower=0.05)`. All omitted values come from the frozen defaults in config.py.
- Use `accept_neutral=False` to reject the whole tolerance band. The baseline uses True and applies ordinary Metropolis to all moves.
- For six fresh seeds advance seed_start by six. For a paired comparison, keep the same seeds.
- A different cluster needs its own target and reference. Use None for both if unknown, and keep stop_at_target=False.
- Set coordinates=False to save disk space. Coordinate-dependent Excel fields will be blank. The default run needs about 1.64 GB of trace arrays plus space for CSVs and exports.

## Run locally when ready

```bash
caffeinate -i python -u -m src.main_code.global_optimizers.basin_hopping_library.lbh.benchmark
```

The normal command uses experiment(). Passing `--config` overrides that entire function and loads an existing flat LJ JSON preset. The supplied `--config v38_cn9_baseline` is a saved copy of the baseline. A pre-existing `--config v38` may point to a different experiment. Use `--output-root PATH` for another destination or `--full-bundle` to include a second ZIP with the raw proposal CSVs. The optional `--smoke` flag performs a real short search.

Results go to `basin_hopping_data/layered_basin_hopping/benchmarks/`. Each campaign gets its own directory, preset.json, campaign_config.json, progress.json, summaries, analysis_bundle.zip and the original 149-column excel_input.csv. The console reports finished walkers and target hits separately.

## Use from Python

Place imports and function definitions in a script. Keep the parallel launch under the main guard for macOS.

```python
from src.main_code.global_optimizers.basin_hopping_library.parallel_LBH import parallel_layered_basin_hopping
from src.main_code.global_optimizers.basin_hopping_library.LBH import layered_basin_hopping
from src.main_code.global_optimizers.basin_hopping_library.config import ProblemConfig, LBHConfig, BenchmarkConfig
from src.main_code.classes import LennardJones

if __name__ == "__main__":
    problem = ProblemConfig(n_atoms=75, potential=LennardJones())
    config = LBHConfig()
    campaign = parallel_layered_basin_hopping(problem, config, BenchmarkConfig())
    print(campaign)
```

For a single in-memory walker use `result = layered_basin_hopping(problem, config, seed=7530001)`. Access result.best_energy, result.best_coords, result.best_iteration and result.summary. Supply a new directory and coordinates=True for full traces. The single-walker target defaults to None. The parallel function returns the campaign directory and writes the analysis there.

## Files and compatibility

- config.py retains the shared BHConfig, ProblemConfig and MLConfig and adds LayerConfig, LBHConfig and BenchmarkConfig.
- LBH.py contains the sequential walker. parallel_LBH.py manages independent spawned processes. These replace the older scripts with those names. Other code importing older function names from them may need updating.
- lbh/benchmark.py is the experiment entry point. lbh/engine.py keeps the previous engine import path available. lbh/settings.py handles legacy JSON.
- lbh/layers.py, perturbations.py, patience.py and initialization.py implement the search helpers. Shared patience and initialization helpers remain separate so existing team scripts can import them.
- lbh/analysis.py and excel_export.py provide the existing analysis and spreadsheet export. lbh/check_config.py checks the preset and simulated acceptance and restart behaviour. The installer skips identical files.

The existing project supplies classes.py, feature_extraction.py, local_optimizers/bfgs.py and its dependencies. Use Python 3.10+ and the project environment including NumPy, Numba, pandas and joblib (for sending locally defined functions to spawned workers). The campaign uses independent walkers. Existing team scripts are outside this migration.
