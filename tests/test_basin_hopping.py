"""Regression tests for standard BH, feature extraction and data generation.

Run from the repository root with python -m pytest tests/test_basin_hopping.py.
All writes are isolated from the real databank, including when its path is absolute.
"""
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from src.main_code import potentials_calculations as pot
from src.main_code.global_optimizers.basin_hopping_library import basin_hopping as bh
from src.main_code.global_optimizers.basin_hopping_library.config import BHConfig, ProblemConfig
from src.main_code.global_optimizers.basin_hopping_library import feature_extraction as fe

# Preserve the real resolver for the one read-only path-contract test.
_REAL_DATABANK_ROOT = bh._databank_root


# ============================================================================
# Test helpers and isolation fixtures
# ============================================================================

def lj_problem(n_atoms=2, epsilon=1.0, sigma=1.0, local_optimizer=None):
    """Use actual pair-potential factories without importing unrelated optimisers."""
    potential = SimpleNamespace(
        potential_func=pot.make_lennard_jones_potential(epsilon, sigma),
        potential_derivative=pot.make_lennard_jones_derivative(epsilon, sigma),
        potential_str="LJ", potential_parameters=(epsilon, sigma),
        potential_func_njit=pot.make_lennard_jones_potential_njit(
            epsilon, sigma
        ),
        potential_derivative_njit=pot.make_lennard_jones_derivative_njit(
            epsilon, sigma
        ),
    )
    return ProblemConfig(n_atoms=n_atoms, potential=potential,
                         local_optimizer_wrapper=local_optimizer or (lambda x: x.copy()))


@pytest.fixture(autouse=True)
def isolate_rng():
    """Keep stochastic tests reproducible without changing the caller's RNG state.

    Seed NumPy's global generator before each test and restore the saved state
    on fixture teardown. Pytest invokes this fixture automatically.
    """
    state = np.random.get_state()
    np.random.seed(42)
    yield
    np.random.set_state(state)


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    """Patch the absolute resolver, AND isolate relative experiment outputs."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bh, "_databank_root", lambda p: tmp_path / "basin_hopping_data" /
                        "xgboost_basin_hopping" / p.potential_function_type / "databank")
    return bh._databank_root(lj_problem())


def dimer(r):
    """Construct a two-atom cluster with separation r along the x-axis.

    For unit LJ parameters the analytic minimum is at r = 2**(1/6), E = -1.
    Using this geometry makes acceptance and energy assertions interpretable.
    """
    return np.array([[0., 0., 0.], [r, 0., 0.]])


def fixed_candidates(monkeypatch, *distances):
    """Replace random perturbations with a prescribed sequence of dimers.

    Each BH iteration receives the next separation; exhaustion raises
    StopIteration, exposing unexpected extra perturbation calls.
    """
    candidates = iter(dimer(r) for r in distances)
    monkeypatch.setattr(bh, "random_perturbation", lambda *a, **k: next(candidates))


# ============================================================================
# Configuration, physical parameters and paths
# ============================================================================

def test_production_defaults():
    """Check the agreed production settings and immutable BH configuration.

    A default BHConfig must use beta=1, delta=3.5, max_iter=5000 and
    restart_patience=100. Attempting to mutate a frozen field must fail.
    """
    config = BHConfig()
    assert (config.beta, config.delta, config.max_iter, config.restart_patience) == (1., 3.5, 5000, 100)
    with pytest.raises(FrozenInstanceError):
        config.beta = 2


@pytest.mark.parametrize("kwargs,error", [
    ({"beta": -1}, ValueError), ({"beta": True}, TypeError),
    ({"beta": np.nan}, ValueError), ({"delta": 0}, ValueError),
    ({"delta": np.inf}, ValueError), ({"max_iter": 0}, ValueError),
    ({"max_iter": 1.5}, TypeError), ({"restart_patience": 0}, ValueError),
    ({"restart_patience": True}, TypeError),
])
def test_invalid_bh_config(kwargs, error):
    """Reject invalid BH parameters at configuration time.

    Each parametrised case supplies a single invalid field. Negative, zero or
    non-finite values and invalid Python types must raise the specified error
    rather than silently entering an optimisation loop.
    """
    with pytest.raises(error):
        BHConfig(**kwargs)


def test_problem_configuration_and_reference_scaling():
    """Check physical length scales and reference energies for non-unit LJ.

    Use epsilon=2 and sigma=1.5 to test that distances scale with sigma and
    the reference minimum scales with epsilon. Explicit finite targets must
    be accepted; NaN targets, unavailable references and zero atoms must fail.
    This tests general physical support, not an alternative production dataset.
    """
    p = lj_problem(37, epsilon=2., sigma=1.5)
    assert p.characteristic_distance == pytest.approx(2**(1/6)*1.5)
    assert p.cutoff == pytest.approx(1.35*1.5)
    assert p.second_cutoff == pytest.approx(3.)
    assert bh._resolve_target_energy(p) == pytest.approx(2*fe.LJ_GLOBAL_MINIMA[37])
    assert bh._resolve_target_energy(p, -123.) == -123.
    with pytest.raises(ValueError):
        bh._resolve_target_energy(p, np.nan)
    missing = max(fe.LJ_GLOBAL_MINIMA) + 1
    with pytest.raises(ValueError, match="No LJ reference"):
        bh._resolve_target_energy(lj_problem(missing))
    with pytest.raises(ValueError):
        lj_problem(0)


def test_op_configuration_and_schema():
    """Check the tapered OP configuration and its production feature schema.

    Use frequency=7.5 and phase_shift=0.59. Check the characteristic distance
    and the twenty-feature schema. Unlike LJ, OP requires an explicitly
    supplied reference energy for convergence-based optimisation.
    """
    potential = SimpleNamespace(
        potential_func=pot.make_tapered_oscillating_pair_potential(7.5, .59),
        potential_derivative=pot.make_tapered_oscillating_pair_derivative(7.5, .59),
        potential_str="OP", potential_parameters=(7.5, .59),
    )
    p = ProblemConfig(4, potential, lambda x: x.copy())
    assert p.characteristic_distance == pytest.approx(1.717262522)
    assert len(fe.production_feature_names(p)) == 20
    with pytest.raises(ValueError, match="explicit target_energy"):
        bh._resolve_target_energy(p)
    assert bh._resolve_target_energy(p, -10.) == -10.


def test_absolute_databank_location(tmp_path, monkeypatch):
    """Verify that the real databank resolver is independent of working directory.

    Change into a temporary directory, call the original unpatched resolver,
    and compare its result with the path anchored to basin_hopping.py.
    This is a read-only test: no production directory is created or modified.
    """
    expected = Path(bh.__file__).resolve().parents[4] / "basin_hopping_data" / "xgboost_basin_hopping" / "LJ" / "databank"
    monkeypatch.chdir(tmp_path)
    assert _REAL_DATABANK_ROOT(lj_problem()) == expected
    assert expected.is_absolute()


# ============================================================================
# Cluster generation and perturbation
# ============================================================================

def test_random_cluster_seed_and_separation():
    """Verify reproducibility and geometric constraints of initial clusters.

    Generate six LJ atoms twice with the same seed. The coordinates must be
    identical, have shape (6, 3), satisfy the minimum pair separation, and lie
    inside the sphere implied by the configured number density.
    """
    p = lj_problem(6)
    coords = fe.random_cluster(p, seed=18)
    np.testing.assert_array_equal(coords, fe.random_cluster(p, seed=18))
    assert coords.shape == (6, 3)
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    assert np.min(d[np.triu_indices(6, 1)]) >= .8*p.characteristic_distance
    radius = p.characteristic_distance*(3*6/(4*np.pi*.5))**(1/3)
    assert np.max(np.linalg.norm(coords, axis=1)) <= radius


def test_random_perturbation_single_atom():
    """Check that a perturbation moves exactly one atom within the allowed range.

    Use a seeded random generator and a two-atom cluster. Verify the input
    is not modified, the displacement lies between 0.9 and delta=3.5, and an
    invalid upper displacement bound is rejected.
    """
    coords = dimer(1.5)
    original = coords.copy()
    pert = fe.random_perturbation(coords, 3.5, lj_problem(), rng=np.random.default_rng(42))
    shift = np.linalg.norm(pert-coords, axis=1)
    assert np.count_nonzero(shift) == 1
    assert .9 <= shift.max() <= 3.5
    np.testing.assert_array_equal(coords, original)
    with pytest.raises(ValueError):
        fe.random_perturbation(coords, .9, lj_problem())


# ============================================================================
# Standard BH behaviour and stopping rules
# ============================================================================

@pytest.mark.parametrize("coords", [np.zeros((2, 2)), np.zeros((3, 3)), np.array([[0.,0.,0.],[np.nan,0.,0.]])])
def test_invalid_coordinates(coords):
    """Reject malformed or non-finite initial coordinates before optimisation.

    The cases cover an incorrect spatial dimension, a cluster-size mismatch
    and a NaN coordinate. No relaxation or iteration should be needed.
    """
    with pytest.raises(ValueError):
        bh.basin_hopping_opt(coords, lj_problem(), BHConfig(max_iter=1))


def test_stopping_criterion():
    """Verify fixed-length and target-based generation stopping rules.

    Both modes retain the configured three-iteration budget. Only convergence
    mode supplies a reference energy. Check that incompatible targets, zero
    tolerance and a non-boolean mode flag are rejected.
    """
    p, c = lj_problem(), BHConfig(max_iter=3)
    assert bh._data_stopping_criterion(p, c, False, None, 1e-5) == (3, None)
    assert bh._data_stopping_criterion(p, c, True, -1., 1e-5) == (3, -1.)
    with pytest.raises(ValueError):
        bh._data_stopping_criterion(p, c, False, -1., 1e-5)
    with pytest.raises(ValueError):
        bh._data_stopping_criterion(p, c, True, -1., 0.)
    with pytest.raises(TypeError):
        bh._data_stopping_criterion(p, c, "yes", None, 1e-5)


def test_standard_bh_acceptance_best_and_no_recording(monkeypatch, isolated_outputs):
    """Exercise Metropolis acceptance and preservation of the best LJ basin.

    Use identity relaxation and prescribe three proposals: a downhill move to
    the exact dimer minimum, a costly uphill move rejected with draw 0.99,
    and an uphill move accepted with draw 0. The best result must remain at
    E=-1 despite the final accepted uphill move. Confirm two accepted moves,
    three attempts, valid timing, unchanged input and no training recording.
    """
    p = lj_problem()
    rmin = 2**(1/6)
    initial = dimer(1.5)
    fixed_candidates(monkeypatch, rmin, .9, 1.7)
    draws = iter([.99, 0.])  # reject costly uphill move, accept next uphill move
    monkeypatch.setattr(np.random, "rand", lambda: next(draws))
    monkeypatch.setattr(bh, "create_observation", lambda **kw: pytest.fail("ordinary BH extracted features"))
    coords, energy, n, accepted, tbest, total = bh.basin_hopping_opt(
        initial, p, BHConfig(max_iter=3), timed=True)
    assert (n, accepted) == (3, 2)
    assert energy == pytest.approx(-1.)
    np.testing.assert_allclose(coords, dimer(rmin))
    np.testing.assert_array_equal(initial, dimer(1.5))
    assert 0 <= tbest <= total
    assert not isolated_outputs.exists()


def test_real_local_relaxation_lj_dimer():
    """Exercise the actual production default local optimiser, not a mock.

    Start a unit LJ dimer at r=1.3. Initial relaxation should reach E=-1 and
    r=2**(1/6) within numerical tolerance, so convergence requires zero BH
    iterations and zero accepted proposals. This is a physical integration test.
    """
    p = ProblemConfig(n_atoms=2, potential=lj_problem().potential)
    coords, energy, n, accepted, total = bh.bh_rec_std_clusters(
        dimer(1.3), p, BHConfig(max_iter=2), tolerance=1e-5,
    )
    assert energy == pytest.approx(-1., abs=1e-5)
    assert np.linalg.norm(coords[1]-coords[0]) == pytest.approx(2**(1/6), abs=1e-3)
    assert (n, accepted) == (0, 0)  # initial relaxation is not a BH iteration
    assert total >= 0.


def test_convergence_zero_iterations_and_budget(monkeypatch, isolated_outputs):
    """Check both early termination and unsuccessful budget exhaustion.

    An initially optimal dimer requires no BH moves. For an impossible target
    of E=-2, prescribe two candidates and require the algorithm to stop after
    exactly two attempts. Neither ordinary convergence run records training data.
    """
    p = lj_problem()
    result = bh.bh_rec_std_clusters(dimer(2**(1/6)), p, BHConfig(max_iter=3))
    assert result[2:4] == (0, 0)
    fixed_candidates(monkeypatch, 1.6, 1.7)
    result = bh.bh_rec_std_clusters(dimer(1.5), p, BHConfig(max_iter=2), target_energy=-2.)
    assert result[2] == 2
    assert result[1] > -2.
    assert not isolated_outputs.exists()


def test_restart_preserves_global_best(monkeypatch):
    """Ensure stagnation-triggered restarts never discard the best minimum.

    Start at the exact LJ dimer minimum and prescribe non-improving candidates.
    With restart_patience=1, replace restart generation with a worse basin and
    count the calls. Expect two restarts across three iterations, without a
    redundant restart after the final iteration or loss of the global best.
    """
    p = lj_problem()
    fixed_candidates(monkeypatch, 1.8, 3.0, 3.1)
    monkeypatch.setattr(np.random, "rand", lambda: .999999)
    calls = []
    def restart(config):
        calls.append(config)
        return dimer(2.5), p.potential.potential_func(2.5)
    monkeypatch.setattr(bh, "_restart_cluster", restart)
    coords, e, n, _, _, _ = bh.basin_hopping_opt(dimer(2**(1/6)), p, BHConfig(max_iter=3, restart_patience=1))
    assert n == 3 and len(calls) == 2
    assert e == pytest.approx(-1.)
    np.testing.assert_allclose(coords, dimer(2**(1/6)))


def test_restart_patience_tracks_episode_best(monkeypatch):
    """Ensure post-restart improvements defer restarting without a global record.

    Begin at energy -10; reject two uphill candidates, then restart at -2.
    Improve to -3 and -4 at iterations 3 and 4, both worse than -10.
    Two subsequent rejected moves must trigger the next restart at iteration 6,
    not iteration 4. The seventh attempt must leave the global record intact.
    Mock relaxation energies to test the restart policy independently of LJ
    geometry. No training observations or files should be written.
    """
    energies = iter([-10., 10., 10., -3., -4., 10., 10., 10.])
    attempts = []
    restarts = []

    def relax(coords, config):
        attempts.append(coords.copy())
        return coords.copy(), next(energies)

    def restart(config):
        restarts.append(len(attempts) - 1)
        return dimer(2.5), -2.

    monkeypatch.setattr(bh, "_relax_and_evaluate", relax)
    monkeypatch.setattr(bh, "random_perturbation", lambda coords, *args: coords.copy())
    monkeypatch.setattr(bh, "_restart_cluster", restart)
    monkeypatch.setattr(np.random, "rand", lambda: .999999)

    coords, energy, n_iter, accepted, _, _ = bh.basin_hopping_opt(
        dimer(1.3), lj_problem(), BHConfig(max_iter=7, restart_patience=2)
    )

    assert restarts == [2, 6]
    assert (energy, n_iter, accepted) == (-10., 7, 2)
    np.testing.assert_array_equal(coords, dimer(1.3))



# ============================================================================
# Observation collection and reproducible databank generation
# ============================================================================

def test_observations_include_rejection_and_preserve_pre_relaxation(monkeypatch, isolated_outputs):
    # Mutating local relaxation must not change the recorded pre-relaxation features.
    """Verify observation semantics for accepted and rejected proposals.

    Use a mutating local optimiser that relaxes the first candidate from r=1.3
    to the true minimum. The second candidate is rejected. Both must produce
    one labelled row, with the correct run ID, iteration and acceptance label.
    The eight LJ features must describe the pre-relaxation candidate, not its
    mutated coordinates. bh_data_creation returns rows without writing files.
    """
    rmin = 2**(1/6)
    def relax(x):
        if np.isclose(x[1, 0], 1.3):
            x[1, 0] = rmin
        return x
    p = lj_problem(local_optimizer=relax)
    fixed_candidates(monkeypatch, 1.3, .9)
    monkeypatch.setattr(np.random, "rand", lambda: .99)
    _, energy, n, accepted, obs = bh.bh_data_creation(dimer(1.5), 7, p, BHConfig(max_iter=2))
    assert (n, accepted) == (2, 1)
    assert energy == pytest.approx(-1.)
    assert [o["success"] for o in obs] == [1,0]
    assert [bool(o["accepted"]) for o in obs] == [True,False]
    assert [o["iteration"] for o in obs] == [1,2]
    assert all(o["run_id"] == 7 for o in obs)
    names = fe.production_feature_names(p)
    assert len(names) == 8 and list(obs[0])[:8] == names
    assert all(np.isfinite([o[k] for k in names]).all() for o in obs)
    assert obs[0]["minimum_distance_after"] == pytest.approx(1.3)
    assert not isolated_outputs.exists()


def test_generate_data_writes_databank_and_summary(monkeypatch, isolated_outputs, tmp_path):
    """Exercise reproducible fixed-length data generation and persistence.

    Generate two three-iteration LJ4 trajectories with master_seed=17. Expect
    one canonical CSV per trajectory, correct energy accounting, separate
    experiment metadata and a summary linking to both files. Repeating the
    same seeded experiment must raise FileExistsError and leave existing
    trajectory bytes unchanged. All outputs live in pytest's temporary tree.
    """
    p, c = lj_problem(4), BHConfig(max_iter=3)
    bh.generate_data(p, c, n_bh_runs=2, master_seed=17)
    files = sorted((isolated_outputs/"LJ4").glob("run_standard_*.csv"))
    assert len(files) == 2
    for path in files:
        df = pd.read_csv(path, dtype={"run_id": str})
        assert list(df.columns) == fe.production_feature_names(p)+bh.DATABANK_METADATA_COLUMNS+bh.DATABANK_RUN_METADATA_COLUMNS
        assert len(df) == 3 and df.iteration.tolist() == [1,2,3]
        assert df.run_id.eq(path.stem.removeprefix("run_")).all()
        assert df.run_completed.all() and df.predicted_probability.isna().all()
        assert df.selection_strategy.eq("standard_bh").all()
        np.testing.assert_allclose(df.energy_after_optimization-df.energy_before, df.delta_energy)
    summaries = list(tmp_path.glob("basin_hopping_data/xgboost_basin_hopping/LJ/data_generation/LJ4/*/summary.csv"))
    assert len(summaries) == 1
    summary = pd.read_csv(summaries[0])
    assert summary.n_observations.tolist() == [3,3]
    assert {Path(x).resolve() for x in summary.databank_path} == {x.resolve() for x in files}
    metadata = json.loads(summaries[0].with_name("metadata.json").read_text())
    assert metadata["master_seed"] == 17 and metadata["observation_storage"] == "databank"
    before = {f: f.read_bytes() for f in files}
    with pytest.raises(FileExistsError):
        bh.generate_data(p, c, n_bh_runs=2, master_seed=17)
    assert {f: f.read_bytes() for f in files} == before


def test_generate_data_restores_global_rng(isolated_outputs):
    """Ensure seeded generation does not disturb the caller's random stream.

    Compare the complete NumPy global RNG state before and after generation,
    including the internal state array, position and cached Gaussian state.
    """
    before = np.random.get_state()
    bh.generate_data(lj_problem(3), BHConfig(max_iter=1), n_bh_runs=1, master_seed=9)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_zero_observation_generation(monkeypatch, isolated_outputs, tmp_path):
    """Check persistence when initial relaxation already reaches the target.

    Force the initial geometry to be the exact LJ2 minimum. A converged run
    with zero perturbations must appear in the experiment summary but must
    not create an empty training CSV or claim a databank file exists.
    """
    monkeypatch.setattr(bh, "random_cluster", lambda **kw: dimer(2**(1/6)))
    bh.generate_data(lj_problem(), BHConfig(max_iter=1), 1, until_global_minimum=True, target_energy=-1., master_seed=9)
    assert not list(isolated_outputs.rglob("run_*.csv"))
    summary_path, = tmp_path.glob("basin_hopping_data/xgboost_basin_hopping/LJ/data_generation/LJ2/*/summary.csv")
    summary = pd.read_csv(summary_path)
    assert summary.n_observations.tolist() == [0]
    assert summary.databank_path.isna().all()
    assert summary.target_reached.all()


# ============================================================================
# Benchmarking and output isolation
# ============================================================================

def test_benchmark_output_and_no_databank(isolated_outputs, tmp_path):
    """Verify benchmark outputs and training-data isolation.

    Run two short LJ2 trials against an unreachable target to guarantee two
    attempts per trial. Check the deterministic seed policy, failure status,
    trajectory CSV, summary, metadata and plot; no databank may be created.
    """
    df = bh.benchmark_bh(lj_problem(), BHConfig(max_iter=2), n_runs=2, target_energy=-2., experiment_name="pytest")
    assert df.seed.tolist() == [200000,200001]
    assert df.iterations.tolist() == [2,2]
    assert not df.target_reached.any()
    trajectory, = tmp_path.glob("basin_hopping_data/**/trajectories.csv")
    assert trajectory.with_name("metadata.json").is_file()
    assert trajectory.with_name("summary.csv").is_file()
    assert list((tmp_path/"plots").rglob("*.png"))
    assert not isolated_outputs.exists()
