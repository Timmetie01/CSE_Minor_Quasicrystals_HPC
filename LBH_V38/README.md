# Layered basin hopping · V38 CN9

This is a replacement package for the existing CSE_Minor_Quasicrystals_HPC repository.
The installer backs up changes, leaves existing JSON presets and team files in place, and does not start an experiment.

## Install on macOS

Extract the ZIP into Downloads. Open Terminal at your repository root with the icosahedral environment active.

```bash
python ~/Downloads/LBH_V38/install_lbh.py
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
