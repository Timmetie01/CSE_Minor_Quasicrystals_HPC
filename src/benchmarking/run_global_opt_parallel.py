from src.main_code.classes import LennardJones, Optimizer
from src.main_code.local_optimizers import bfgs
from concurrent.futures import ProcessPoolExecutor, as_completed

def worker_run(N_atoms, N_runs=1):
    Pot = LennardJones(1, 1)
    Opt = Optimizer(Pot)
    for i in range(N_runs):
        Opt.basin_hopping(
            N_atoms,
            bfgs.lbfgs_njit,
            max_iter=5000,
            perturbation_type="random",
            log_info="5000 iters, random perturbation",
        )
        Opt.genetic_algorithm(
            N_atoms,
            number_of_iterations=200,
            Pop_size=100,
            log_info="200 iters, Pop=100",
        )


if __name__ == "__main__":
    max_workers = 8
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(worker_run, N_atoms, N_runs=3)
            for N_atoms in range(1, 151)
        ]
        for future in as_completed(futures):
            future.result()  # Surfaces any worker exception instead of hiding it