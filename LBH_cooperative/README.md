# Cooperative LBH for V38

Use this extension with the existing V38 project, including its local optimiser and potential. It runs one team on one computer. It keeps results in memory and prints progress to the terminal. The original independent sandbox and recorded benchmark remain available.

## Install from the repository root

Use the project's Python 3.12 environment with NumPy, Numba and the existing V38 dependencies. The V38 serializer can use joblib for locally defined potential functions.

```bash
conda activate icosahedral
unzip LBH_cooperative.zip
python LBH_cooperative/install.py --preview
python LBH_cooperative/install.py
python sandbox_parallel.py --dry-run
```

Skip unzip if the archive has already been extracted here. The dry run checks settings without launching workers. To run the synthetic tests, including a six-process race for three slots, use

```bash
python -m src.main_code.global_optimizers.basin_hopping_library.lbh.check_cooperation -v
```

## Run one team

Edit the installed **sandbox_parallel.py in the repository root**. Use TEAM for communication and SEARCH for the algorithm. Start on macOS with

```bash
caffeinate -i python -u sandbox_parallel.py
```

The default is six processes with 50,000 proposals each, or 300,000 total. For a shorter test, set max_iter to 10_000. A limit of 4,000 or less cannot exercise adoption with these settings. Even a longer run can finish before everyone has completed warmup because improvements reset patience.

| Setting | Default | Meaning |
|---|---|---|
| N_ATOMS and TARGET | 75 and −397.492331 | Use the matching target or None for other sizes |
| SEED_START | 7,530,001 | W1 starts here. W6 uses 7,530,006 |
| PROGRESS_EVERY | 5,000 | Proposal interval for each worker. Zero turns updates off |
| SHOW_ADOPTIONS | True | Print plan, warmup opening and donor details |
| workers | 6 | One process per walker with a private random stream |
| warmup_episodes | 2 | Global patience expirations required from every worker |
| adoption_fraction | 0.5 | Floor of fraction times workers, at least one for positive fractions |
| allow_self_adoption | False | The current supplier cannot claim its own record |
| min_global_improvement | 0.00001 | Cumulative decrease from the generation's starting energy to renew slots |
| global_patience | 2,000 | Attempts since a meaningful episode-best improvement |
| patience multipliers | 1, 2, 1 | Surface, intermediate, core. Scale the size at phase entry |
| Metropolis betas | 2, 1.2, 1 | Same layer order. Standard neutral handling enabled |
| Layer rules | distance < 1.4, CN < 9, radius ≤ 1.3 | Surface first, core from the remainder, all others intermediate |

V38 magnitude distributions come from your local LBHConfig defaults. Each worker uses the same layer settings before and after an adoption.

## What happens at a restart

1. Workers report improvements to their all-time best, including initial and random starts. Only a lower energy can update base camp. Ordinary proposals run without a shared lock.
2. Faster workers restart randomly until every worker has exhausted global patience twice. There is no waiting barrier. The last arrival may claim immediately if eligible. Running out of budget alone never counts as a patience expiration.
3. At a patience expiration, one lock protects the eligibility check, coordinate copy and quota decrement. Arrival order is lock acquisition order. The first three distinct eligible workers can adopt in a six-worker team. Others restart randomly. A final expiration with no proposals left cannot consume a slot.
4. Adopters receive independent copies of the relaxed coordinates and energy. They skip a redundant relaxation, reclassify the atoms, reset both patience counters, and start with the first nonempty layer. Every worker retains its random stream, lifetime record and remaining proposal budget.
5. The team tracks the exact lowest energy. A small refinement updates the coordinates and supplier within the same generation. It cannot restore consumed slots. A cumulative drop of at least 0.00001 immediately replaces the old allowance with three fresh slots. Deferred claims on the old record expire. A worker already searching continues uninterrupted.

A generation uses energy as its identifier for sharing purposes. There is no structural fingerprint comparison. Three available slots are a cap, with no guarantee that three workers use them before a new record or the end of the run.

## Reading the result

An adoption line such as `W4 | it 8,000 | adopted G12 from W2` means W4 started a new episode using W2's structure after 8,000 of W4's own proposals. G12 counts qualifying team records, including records from warmup. Lines from concurrent processes may appear out of order.

The final table separates random restarts from adoptions. Expirations can exceed their sum by one if the final proposal used up patience. Best seen includes adopted structures. The team first hit credits the original discovery. The target threshold is TARGET + SEARCH.min_improvement. Every worker continues to its budget.

To inspect the winning coordinates in memory, start `python -i` in the repo root, then enter

```python
import sandbox_parallel as trial
result = trial.main()
print(result.best_energy, result.best_coords.shape)
print(result.walkers[0].summary["adoptions"])
```

Python IDs are zero-based. Worker 0 prints as W1. No CSV, coordinate archive, workbook input or campaign directory is generated. The interpreter discards unsaved results on exit. Normal Python and Numba caches may still be written.

For a comparison, set adoption_fraction to 0 with the same seeds and budget. Use multiple seed blocks and compare success per team, wall time to the first discovery and best energy at equal budgets. Workers can share successes, so treating them as independent trials would inflate the sample size. Scheduling can change claim order even with identical seeds.

## Files and rollback

The installer updates the repository's basin_hopping_library package. It appends CooperationConfig to config.py and adds optional restart hooks through a replacement LBH.py verified against the two known V38 releases. It adds base_camp.py, parallel_cooperative_LBH.py, lbh/check_cooperation.py and the root sandbox_parallel.py. It leaves benchmark.py, parallel_LBH.py, sandbox.py, JSON presets and data alone.

The backup is under `.lbh_backups/cooperative_TIMESTAMP/`. Restore the backed-up files to their matching paths and review added.txt for files created by the installer. Preserve any subsequent edits before removing additions. A preview writes nothing. The installer refuses conflicting files before making changes.
