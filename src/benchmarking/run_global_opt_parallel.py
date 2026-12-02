from src.main_code.classes import LennardJones, Optimizer, OscillatingPair
from src.main_code.local_optimizers import bfgs
from concurrent.futures import ProcessPoolExecutor, as_completed

def worker_run(N_atoms, N_runs=1):
    Pot = OscillatingPair()
    Opt = Optimizer(Pot)
    for i in range(N_runs):
        # Opt.basin_hopping(
        #     N_atoms,
        #     bfgs.lbfgs_njit,
        #     max_iter=10000,
        #     perturbation_type="random",
        #     log_info="10000 iters, random perturbation",
        # )
        Opt.genetic_algorithm(
            N_atoms,
            number_of_iterations=200,
            Pop_size=max(100, 2*N_atoms),
            log_info=f"200 iters, Pop={max(100, 2 * N_atoms)}",
        )


if __name__ == "__main__":
    max_workers = 32
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(worker_run, N_atoms, N_runs=1)
            for N_atoms in range(2, 75)
        ]
        for future in as_completed(futures):
            future.result()  # Surfaces any worker exception instead of hiding it