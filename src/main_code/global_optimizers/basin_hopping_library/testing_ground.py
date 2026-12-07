from src.main_code.classes import LennardJones

from .config import ProblemConfig, BHConfig
from .basin_hopping import benchmark_bh


problem_config = ProblemConfig(
    n_atoms=30,
    potential=LennardJones(
        epsilon=1.0,
        sigma=1.0,
    ),
)

bh_config = BHConfig(
    beta=5.0,
    delta=3.5,
    max_iter=20000,
)


if __name__ == "__main__":

    benchmark_bh(
        problem_config=problem_config,
        bh_config=bh_config,
        n_runs=50,
        tolerance=1e-5,
    )