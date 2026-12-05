


#============================================================================================================================
#============================================================================================================================
#========= WARNING: THE TESTS REQUIRING PARALLELISM CAN NOT BE RAN AUTOMATICALLY BY VS CODE, USE COMMAND LINE BELOW: ========
#               mpiexec -n 4 "C:\Program Files\Python313\python.exe" -m pytest tests/test_GA_parallel.py -v -s
#===== REPLACE PYTHON INTERPRETER IF REQUIRED. READ TERMINAL TO CHECK IF THEY PASS, OVERVIEW IN VS CODE DOES NOT UPDATE =====
#============================================================================================================================
#============================================================================================================================
import numpy as np
import pytest
from mpi4py import MPI

from src.main_code.classes import OscillatingPair
from src.main_code.local_optimizers.bfgs import lbfgs_njit, BFGS
from src.main_code.local_optimizers.fire import FIRE
from src.main_code.global_optimizers.ga_parallel import (
    parallel_genetic_algorithm,
    _update_population,
    _principal_moments_of_inertia,
    _select_parents,
    _select_single,
    _mutate,
    _crossover,
)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


@pytest.mark.skipif(rank != 0, reason="Run helper tests on Rank 0 only")
def test_principal_moments_of_inertia():
    rng = np.random.default_rng(42)
    coords = rng.normal(size=(12, 3))
    base = _principal_moments_of_inertia(coords)

    assert np.all(np.diff(base) >= 0)  # Sorted ascending
    assert np.allclose(base, _principal_moments_of_inertia(coords + [10.0, -5.0, 2.0]))  # Translation invariant
    assert np.allclose(base, _principal_moments_of_inertia(coords[:, [1, 2, 0]]))  # Rotation/axis-swap invariant


@pytest.mark.skipif(rank != 0, reason="Run helper tests on Rank 0 only")
def test_update_population():
    rng = np.random.default_rng(10)
    pop = []

    # Sorting & pop_size cap
    for idx, e in enumerate([-5.0, -12.0, -8.0, -3.0]):
        pop = _update_population(pop, energy=e, relaxed_coords=rng.normal(scale=idx + 1, size=(6, 3)), pop_size=3)
    assert [e for e, _ in pop] == [-12.0, -8.0, -5.0]

    # Duplicate isomer rejection (same energy + shifted/rotated coords)
    isomer_coords = pop[0][1][:, [1, 2, 0]] + 4.0
    pop = _update_population(pop, energy=-12.0, relaxed_coords=isomer_coords, pop_size=3)
    assert len(pop) == 3

    # Better unique structure replaces worst (-5.0)
    pop = _update_population(pop, energy=-9.5, relaxed_coords=rng.normal(scale=20.0, size=(6, 3)), pop_size=3)
    assert [e for e, _ in pop] == [-12.0, -9.5, -8.0]


@pytest.mark.skipif(rank != 0, reason="Run helper tests on Rank 0 only")
def test_selection_operators():
    rng = np.random.default_rng(30)
    pop = [(float(i), np.full((5, 3), float(i))) for i in range(10)]

    for _ in range(20):
        p1, p2 = _select_parents(pop, cutoff_perc=0.5, rng=rng)
        assert p1[0, 0] < 5.0 and p2[0, 0] < 5.0
        assert not np.array_equal(p1, p2)

        single = _select_single(pop, cutoff_perc=0.5, rng=rng)
        assert single[0, 0] < 5.0


@pytest.mark.skipif(rank != 0, reason="Run helper tests on Rank 0 only")
def test_mutate_and_crossover():
    rng = np.random.default_rng(40)
    p1 = rng.normal(size=(10, 3))
    p2 = rng.normal(size=(10, 3))

    mutated = _mutate(p1, rng=rng, max_frac=0.2)
    assert mutated.shape == p1.shape and not np.allclose(mutated, p1)

    child = _crossover(p1, p2, max_frac=0.2, rng=rng)
    assert child.shape == (10, 3)

    # Fallback when cut_splice fails (identical zero coordinates)
    zeros = np.zeros((10, 3))
    assert _crossover(zeros, zeros, max_frac=0.2, rng=rng).shape == (10, 3)


@pytest.mark.skipif(size < 2, reason="Requires mpiexec -n 4 ...")
def test_invalid_atom_count():
    with pytest.raises(ValueError, match="atom_count"):
        parallel_genetic_algorithm(atom_count=1, potential=OscillatingPair(), log_info=False)


@pytest.mark.skipif(size < 2, reason="Requires mpiexec -n 4 ...")
@pytest.mark.parametrize("optimizer", [lbfgs_njit, BFGS, FIRE])
def test_parallel_ga_end_to_end(optimizer):
    pop = parallel_genetic_algorithm(
        atom_count=7,
        potential=OscillatingPair(),
        pop_size=8,
        total_evaluations=16,
        local_optimizer=optimizer,
        seed=123,
        log_info=False,
    )

    if rank == 0:
        energies = [e for e, _ in pop]
        assert 1 <= len(pop) <= 8
        assert energies == sorted(energies)
        assert pop[0][0] < 0.0
        assert pop[0][1].shape == (7, 3)
    else:
        assert pop is None