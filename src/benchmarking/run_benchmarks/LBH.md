# Layered basin hopping benchmarks

Run from the repository root in the project environment. Use the same Python
dependencies as GA plus Numba. No MPI launcher or GPU is required.

| Command module suffix | Slurm nodes | Tasks | CPUs per task |
|---|---:|---:|---:|
| bench_lbh | 1 | 1 | 1 |
| bench_lbh_parallel | 1 | 1 | N, matching --workers N, N >= 2 |

The parent coordinates the workers. Allocate one CPU per walker. Keep the
whole team on one node because the shared best and locks use shared memory.
Six CPUs for LJ and ten for OP reproduce the earlier team sizes. These are
starting points, not measured scaling optima. For a scaling comparison use
2, 4 and 8 CPUs on the same hardware. Run one Slurm array element per seed
if you want independent trials on separate nodes.

## Examples

    python -m src.benchmarking.run_benchmarks.bench_lbh --potential LJ --n-atoms 75 --budget-s 60 --seeds 3
    python -m src.benchmarking.run_benchmarks.bench_lbh_parallel --potential OP --n-atoms 70 --workers 10 --budget-s 60 --seed-offset 7

In a Slurm batch file after activating the project environment, use e.g.

    #SBATCH --nodes=1
    #SBATCH --ntasks=1
    #SBATCH --cpus-per-task=6
    #SBATCH --array=0-9
    srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" python -u -m src.benchmarking.run_benchmarks.bench_lbh_parallel --potential LJ --n-atoms 75 --workers "$SLURM_CPUS_PER_TASK" --budget-s 60 --seed-offset "$SLURM_ARRAY_TASK_ID"

Put #SBATCH directives immediately after the shebang, before executable lines.
Reserve extra Slurm time for imports, process creation, JIT compilation and saving.
The seconds budget applies per trial, not to the full batch. An in-progress local
solve can finish late. Its result is discarded. If no valid initial minimum fits,
BenchmarkRun warns and skips output. Increase the seconds budget in that case.

## Conventions

- Use --help for available overrides. Defaults come from lbh_defaults, including
  LJ V38 (two warmup episodes, half adoption) and tapered OP V2 (one, full).
  Sequential mode uses the same search settings without adoption.
- Trial k uses seeds k*N through k*N+N-1, where N is the worker count. A trial
  produces one JSON under data/benchmarks, with the schedule in hyperparams.
  Compare teams as replicates, not individual walkers. Asynchronous order varies.
- --budget-evals counts completed local relaxations across the team. Starts,
  restarts and disconnected relaxed trials consume budget. Reusing an adopted
  structure does not. Rejected disconnected trials cannot improve a record.
  The first E mod N workers each receive one extra evaluation. With both
  limits, the shared parser labels the run by evaluations and stores the time
  cap in hyperparams. The usual 50,000-proposal limit is disabled.
- A target measures success without ending the trial. The shared writer looks up
  unit LJ energies through N=150. Supply --target-energy for a known OP target.
- Check integration without writing to the benchmark database with
  python -m unittest discover -s tests -p test_lbh_benchmarks.py
