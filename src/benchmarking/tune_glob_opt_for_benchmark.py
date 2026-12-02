import time as t
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm
from src.main_code.classes import LennardJones, Optimizer
from src.main_code.local_optimizers import bfgs
from data.data_handling import read_LJwales_data


def _worker_run(method_name: str, N_atoms: int, iters: int, opt_pot: float, tol: float):
    """Executed inside each parallel worker process."""
    pot = LennardJones(1, 1)
    opt = Optimizer(pot)

    t0 = t.time()
    if method_name == "Basin Hopping":
        coords = opt.basin_hopping(N_atoms, bfgs.lbfgs_njit, max_iter=iters)
    elif method_name == "Parallel Tempering (Numba)":
        coords = opt.parallel_tempering_numba(N_atoms, bfgs.lbfgs_njit, N_sweeps=iters)
    elif method_name == "Genetic Algorithm":
        coords = opt.genetic_algorithm(N_atoms, bfgs.lbfgs_njit, number_of_iterations=iters)
    elif method_name == "Simulated Annealing":
        coords = opt.simulated_annealing(N_atoms, bfgs.lbfgs_njit, steps_per_atom=iters)
    else:
        raise ValueError(f"Unknown method: {method_name}")

    dt = t.time() - t0
    hit = abs(pot.potential(coords) - opt_pot) <= tol
    return dt, hit


def evaluate_hit_rate(
    method_name: str,
    N_atoms: int,
    iters: int,
    opt_pot: float,
    target_rate: float = 0.95,
    n_eval: int = 20,
    tol: float = 1e-4,
    desc: str = "",
    early_stop: bool = True,
    max_workers: int | None = 8,
):
    """
    Runs `n_eval` independent trials in parallel across CPU cores to evaluate how often a method hits the global minimum
    Cancels remaining queued trials early if reaching `target_rate` becomes impossible.
    """
    times = []
    hits = 0
    min_hits_needed = int(np.ceil(target_rate * n_eval))
    max_allowed_misses = n_eval - min_hits_needed
    aborted = False

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_worker_run, method_name, N_atoms, iters, opt_pot, tol)
            for _ in range(n_eval)
        ]

        pbar = tqdm(total=n_eval, desc=desc, unit="run", leave=False)
        for fut in as_completed(futures):
            dt, hit = fut.result()
            times.append(dt)
            if hit:
                hits += 1

            completed = len(times)
            misses = completed - hits
            curr_rate = 100.0 * hits / completed
            pbar.update(1)
            pbar.set_postfix(
                hits=f"{hits}/{completed} ({curr_rate:.0f}%)",
                last=f"{dt:.1f}s",
                avg=f"{np.mean(times):.1f}s",
            )

            if early_stop and misses > max_allowed_misses:
                aborted = True
                for pending in futures:
                    pending.cancel()
                break

        pbar.close()

    return hits / len(times), float(np.mean(times)), float(np.std(times)), aborted


def find_95_percent_iters(
    name: str,
    N_atoms: int,
    opt_pot: float,
    init_iters: int,
    min_iters: int,
    max_iters: int,
    target_rate: float = 0.95,
    n_eval: int = 20,
    bisect_steps: int = 4,
    early_stop: bool = True,
    max_workers: int | None = None,
):
    """
    Automatically adjusts iteration count via bracketing (repeated multiplication by 1.6 or division by 2) + binary search
    until success rate >= target_rate (default 95%), printing live progress.
    """
    t_method_start = t.time()
    print(f"\n{'='*72}")
    print(f"Calibrating {name} | N={N_atoms} | Target >= {target_rate*100:.0f}% ({int(np.ceil(target_rate*n_eval))}/{n_eval} hits)")
    print(f"{'='*72}")

    low_fail = None
    high_pass = None
    best_stats = None

    curr_iters = int(np.clip(init_iters, min_iters, max_iters))
    attempt = 0

    # Bracketing phase
    while True:
        attempt += 1
        rate, mean_t, std_t, aborted = evaluate_hit_rate(
            method_name=name,
            N_atoms=N_atoms,
            iters=curr_iters,
            opt_pot=opt_pot,
            target_rate=target_rate,
            n_eval=n_eval,
            desc=f"[Bracket #{attempt}] iters={curr_iters}",
            early_stop=early_stop,
            max_workers=max_workers,
        )
        status = "EARLY-BAIL (FAIL)" if aborted else ("PASS" if rate >= target_rate else "FAIL")
        elapsed = t.time() - t_method_start
        print(
            f"  [Bracket #{attempt}] iters={curr_iters:<8d} | {status:<17s} | "
            f"rate={rate*100:5.1f}% | avg={mean_t:6.2f}s ± {std_t:4.2f}s | elapsed={elapsed/60:5.1f}m"
        )

        if rate >= target_rate:
            high_pass = curr_iters
            best_stats = (curr_iters, rate, mean_t, std_t)
            if curr_iters <= min_iters or (low_fail is not None):
                break
            curr_iters = max(min_iters, curr_iters // 2)
        else:
            low_fail = curr_iters
            if curr_iters >= max_iters or (high_pass is not None):
                break
            curr_iters = min(max_iters, int(curr_iters * 1.6))

    if high_pass is None:
        total_min = (t.time() - t_method_start) / 60
        print(f"  => {name} did not reach {target_rate*100:.0f}% before max_iters={max_iters} (took {total_min:.1f} min).")
        return curr_iters, rate, mean_t, std_t

    # Binary search between low_fail and high_pass to trim excess runtime
    if low_fail is not None:
        for b_step in range(1, bisect_steps + 1):
            if high_pass - low_fail <= max(10, int(0.05 * high_pass)):
                break
            mid = (low_fail + high_pass) // 2
            rate, mean_t, std_t, aborted = evaluate_hit_rate(
                method_name=name,
                N_atoms=N_atoms,
                iters=mid,
                opt_pot=opt_pot,
                target_rate=target_rate,
                n_eval=n_eval,
                desc=f"[Bisect {b_step}/{bisect_steps}] iters={mid}",
                early_stop=early_stop,
                max_workers=max_workers,
            )
            status = "EARLY-BAIL (FAIL)" if aborted else ("PASS" if rate >= target_rate else "FAIL")
            elapsed = t.time() - t_method_start
            print(
                f"  [Bisect {b_step}/{bisect_steps}] iters={mid:<8d} | {status:<17s} | "
                f"rate={rate*100:5.1f}% | avg={mean_t:6.2f}s ± {std_t:4.2f}s | elapsed={elapsed/60:5.1f}m"
            )

            if rate >= target_rate:
                high_pass = mid
                best_stats = (mid, rate, mean_t, std_t)
            else:
                low_fail = mid

    opt_iters, final_rate, final_t, final_std = best_stats
    total_min = (t.time() - t_method_start) / 60
    print(
        f"  => DONE {name}: iters={opt_iters} | hit_rate={final_rate*100:.1f}% | "
        f"avg_time={final_t:.2f}s ± {final_std:.2f}s | total_elapsed={total_min:.1f} min"
    )
    return best_stats


if __name__ == "__main__":
    N_atoms = 50
    Potential = LennardJones(1, 1)
    Opt = Optimizer(Potential)
    opt_pot = Potential.potential(read_LJwales_data(N_atoms))

    print("Compiling Numba JIT functions once before spawning workers...")
    t_jit = t.time()
    Opt.basin_hopping(N_atoms, bfgs.lbfgs_njit, max_iter=5)
    Opt.genetic_algorithm(N_atoms, 'lbfgs_njit', number_of_iterations=5)
    Opt.parallel_tempering_numba(N_atoms, N_sweeps=10)
    print(f"JIT compilation finished in {t.time() - t_jit:.1f}s.")

    t_all = t.time()
    results = {}

    results["Basin Hopping"] = find_95_percent_iters(
        name="Basin Hopping",
        N_atoms=N_atoms,
        opt_pot=opt_pot,
        init_iters=5000,
        min_iters=500,
        max_iters=50_000,
        n_eval=40,
    )

    # results["Parallel Tempering (Numba)"] = find_95_percent_iters(
    #     name="Parallel Tempering (Numba),
    #     N_atoms=N_atoms,
    #     opt_pot=opt_pot,
    #     init_iters=100_000,
    #     min_iters=10_000,
    #     max_iters=1_000_000,
    #     n_eval=40,
    # )

    results["Genetic Algorithm"] = find_95_percent_iters(
        name="Genetic Algorithm",
        N_atoms=N_atoms,
        opt_pot=opt_pot,
        init_iters=50,
        min_iters=20,
        max_iters=2000,
        n_eval=40,
    )

    # results["Simulated Annealing"] = find_95_percent_iters(
    #     name="Simulated Annealing",
    #     N_atoms=N_atoms,
    #     opt_pot=opt_pot,
    #     init_iters=20_000,
    #     min_iters=1000,
    #     max_iters=200_000,
    #     n_eval=20
    # )

    print(f"\n{'='*72}")
    print(f"FINAL CALIBRATION SUMMARY (N={N_atoms}, total time: {(t.time() - t_all)/60:.1f} min)")
    print(f"{'='*72}")
    for method_name, (iters, rate, mean_t, std_t) in results.items():
        print(f"  {method_name:<28s} | iters={iters:<8d} | rate={rate*100:5.1f}% | runtime={mean_t:6.2f}s ± {std_t:4.2f}s")

#iters for 50 atoms: 
# Basin-hopping: 6400 (initial 2500, 40 tries per iteration)
# Genetic: 654: 9/10 (initial 100, 40 tries per iteration)
# Parallel Tempering (JIT): 300_000  (initial 10_000sa, 40 tries per iteration (cut short after 4 hours, took last guess))
# Simulated Annealing: Does not converge consistently for any iteration count.
