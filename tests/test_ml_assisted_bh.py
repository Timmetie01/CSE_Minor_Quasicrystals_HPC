"""Regression tests for XGBoost-assisted BH and the public training interface.

Run from the repository root with python -m pytest tests/test_ml_assisted_bh.py.
No external training databank or pretrained model is needed. Tests patch both
modules' path resolver bindings to protect the real training databank.
"""
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.main_code import potentials_calculations as pot
from src.main_code.global_optimizers.basin_hopping_library import basin_hopping as bh
from src.main_code.global_optimizers.basin_hopping_library import ml_assisted_bh as ml
from src.main_code.global_optimizers.basin_hopping_library.config import BHConfig, MLConfig, ProblemConfig
from src.main_code.global_optimizers.basin_hopping_library.feature_extraction import production_feature_names


# ============================================================================
# Fixtures, synthetic trajectories and controlled candidate pools
# ============================================================================

def problem(n=2, epsilon=1.):
    """Create a unit-sigma LJ problem with an identity local optimiser.

    Real pair-potential factories are used while numerical relaxation is
    bypassed. The optional epsilon is used for incompatibility tests.
    """
    p = SimpleNamespace(potential_func=pot.make_lennard_jones_potential(epsilon, 1.),
                        potential_derivative=pot.make_lennard_jones_derivative(epsilon, 1.),
                        potential_str="LJ", potential_parameters=(epsilon,1.))
    return ProblemConfig(n, p, lambda x: x.copy())


def dimer(r=1.5):
    """Return a two-atom cluster separated by r along the x-axis."""
    return np.array([[0.,0.,0.],[r,0.,0.]])


def classifier():
    """Return a small, deterministic, unfitted XGBoost classifier.

    Three shallow trees and one thread keep tests fast; these settings are
    not the tuned production hyperparameters.
    """
    return XGBClassifier(n_estimators=3, max_depth=2, n_jobs=1, random_state=42, verbosity=0)


@pytest.fixture(autouse=True)
def isolated_databank(tmp_path, monkeypatch):
    """Isolate every test from the production databank and output directories.

    Both modules bind the shared resolver separately, so patch both bindings.
    Also redirect relative benchmark outputs and restore NumPy's RNG state on
    teardown. This fixture runs automatically for every test in this module.
    """
    state = np.random.get_state()
    np.random.seed(42)
    monkeypatch.chdir(tmp_path)
    def root(p):
        return tmp_path / "basin_hopping_data" / "xgboost_basin_hopping" / p.potential_function_type / "databank"
    monkeypatch.setattr(bh, "_databank_root", root)
    monkeypatch.setattr(ml, "_databank_root", root)
    yield root(problem())
    np.random.set_state(state)


@pytest.fixture
def fitted_model():
    """Fit a real binary classifier on a tiny named synthetic feature matrix.

    Use the canonical LJ feature order and balanced labels. This intentionally
    lacks production training provenance until a test explicitly adds it.
    """
    names = production_feature_names(problem())
    x = pd.DataFrame(np.random.default_rng(11).normal(size=(12,len(names))), columns=names)
    model = classifier().fit(x, np.array([0,1]*6))
    return model


def mark_verified(model, p):
    # For loop/persistence unit tests only; real provenance is exercised by training tests.
    """Attach synthetic provenance for focused loop and persistence tests.

    This bypasses actual databank training only where training is not under
    test. Separate tests exercise the real generalised trainer and its metadata.
    """
    ml._set_model_provenance(model, p, {"training_mode":"generalised", "verified":True})
    return model


def write_run(p, run_id, labels, *, completed=True, base=0.):
    """Synthetic, deterministic labelled rows using the real shared writer."""
    rows = []
    for i, label in enumerate(labels, 1):
        row = {name: float(base+i+j) for j,name in enumerate(production_feature_names(p))}
        energy_before = -2.
        energy_after = energy_before + (-.1 if label else .1)
        row.update(n_atoms=p.n_atoms, run_id=run_id, iteration=i,
                   energy_before=energy_before, energy_after_optimization=energy_after,
                   delta_energy=energy_after-energy_before, success=label,
                   accepted=bool(label), predicted_probability=np.nan,
                   best_energy_before=-2., selection_strategy="standard_bh",
                   n_pert_candidates=1, beta=1., delta=3.5)
        rows.append(row)
    return bh._save_xgb_databank_run(rows,p,run_id,bh_config=BHConfig(max_iter=len(labels)),
                                    run_completed=completed,target_energy=None,tolerance=1e-5)


def patch_pool(monkeypatch, model, energies, *, probs=(.2,.9,.5), draw=.0):
    """Control predictions and realised energies independently of geometry.

    Return traces of pool generation and attempted candidate identifiers.
    Actual algorithm selection, acceptance, and invalidation are not mocked.
    """
    generated, attempted, choices = [], [], []
    energies = iter(energies)
    def perturb(coords, delta, p):
        i = len(generated)+1
        generated.append(i)
        candidate = coords.copy()
        candidate[1,0] = 2.+i
        return candidate
    def features(**kw):
        return [float(kw["pert_coords"][1,0])]*len(kw["feature_names"])
    def relax(coords, p):
        if coords[1,0] >= 3:
            attempted.append(int(coords[1,0]-2))
        return coords.copy(), next(energies)
    def predict(x):
        scores = np.asarray(probs[:len(x)])
        return np.column_stack((1-scores,scores))
    def choose(n, p):
        choices.append(np.asarray(p).copy())
        return 0
    monkeypatch.setattr(ml,"random_perturbation",perturb)
    monkeypatch.setattr(ml,"calculate_features",features)
    monkeypatch.setattr(ml,"_relax_and_evaluate",relax)
    monkeypatch.setattr(model,"predict_proba",predict)
    monkeypatch.setattr(np.random,"choice",choose)
    monkeypatch.setattr(np.random,"rand",lambda: draw)
    return generated,attempted,choices


# ============================================================================
# ML configuration
# ============================================================================

def test_ml_defaults():
    """Check the agreed ML defaults: K=80, ten training sizes, hybrid and recording."""
    cfg = MLConfig()
    assert (cfg.n_pert_candidates,cfg.n_training_clusters,cfg.selection_strategy,cfg.record_databank)==(80,10,"hybrid",True)


@pytest.mark.parametrize("kwargs,error",[
    ({"n_pert_candidates":0},ValueError),({"n_pert_candidates":True},TypeError),
    ({"n_training_clusters":0},ValueError),({"n_training_clusters":1.5},TypeError),
    ({"selection_strategy":"invalid"},ValueError),({"selection_strategy":None},TypeError),
    ({"record_databank":1},TypeError),
])
def test_invalid_ml_config(kwargs,error):
    """Reject invalid ML settings before entering prediction or optimisation.

    Parametrised cases exercise non-positive candidate or cluster counts,
    incorrect types, unknown strategy names and non-boolean recording flags.
    """
    with pytest.raises(error):
        MLConfig(**kwargs)


# ============================================================================
# Candidate selection, pool lifecycle and stopping rules
# ============================================================================

@pytest.mark.parametrize("strategy,expected_attempts,expected_generated,expected_choices",[
    ("probabilistic",[1,4,7],9,3),
    ("hybrid",[1,2,3],3,1),
    ("greedy",[2,3,1],3,0),
])
def test_selection_strategy_rejection_pool(monkeypatch,fitted_model,strategy,expected_attempts,expected_generated,expected_choices):
    """Distinguish the three candidate selection strategies under rejection.

    All proposals increase energy and are rejected. Give each fresh pool
    scores (0.2, 0.9, 0.5); force probabilistic draws to choose its first
    candidate. Probabilistic uses three fresh pools (1,4,7); hybrid uses one
    pool (1,2,3); greedy uses one pool (2,3,1). Check candidate counts,
    selection calls, normalised probabilities and unchanged best energy.
    """
    generated,attempted,choices = patch_pool(monkeypatch,fitted_model,[-1.,5.,5.,5.],draw=.99)
    result = ml.ml_basin_hopping_opt(dimer(),fitted_model,problem(),BHConfig(max_iter=3),
                    MLConfig(n_pert_candidates=3,selection_strategy=strategy,record_databank=False))
    assert result[2:4]==(3,0)
    assert result[1]==-1.
    assert attempted==expected_attempts and len(generated)==expected_generated and len(choices)==expected_choices
    if choices:
        np.testing.assert_allclose(choices[0],np.array([.2,.9,.5])/1.6)


@pytest.mark.parametrize("strategy",["hybrid","greedy"])
def test_acceptance_invalidates_pool(monkeypatch,fitted_model,strategy):
    """Check that an accepted move invalidates unused greedy/hybrid candidates.

    Provide two consecutive downhill moves. Each changes the reference basin,
    so the next iteration must generate a new three-candidate pool. Verify
    six candidates in total, two acceptances and the final best energy.
    """
    generated,attempted,_ = patch_pool(monkeypatch,fitted_model,[-1.,-2.,-3.])
    result=ml.ml_basin_hopping_opt(dimer(),fitted_model,problem(),BHConfig(max_iter=2),
                         MLConfig(n_pert_candidates=3,selection_strategy=strategy,record_databank=False))
    assert result[2:4]==(2,2) and result[1]==-3.
    assert len(generated)==6
    assert attempted[1]>=4


def test_pool_exhaustion_and_zero_probabilities(monkeypatch,fitted_model):
    """Check the all-zero probability fallback and pool exhaustion.

    Use a two-candidate hybrid pool with zero success scores. The probabilistic
    selection must fall back to uniform weights. After both candidates are
    rejected, the third iteration must generate a new pool.
    """
    generated,attempted,choices=patch_pool(monkeypatch,fitted_model,[-1.,5.,5.,5.],probs=(0.,0.),draw=.99)
    ml.ml_basin_hopping_opt(dimer(),fitted_model,problem(),BHConfig(max_iter=3),
                       MLConfig(n_pert_candidates=2,selection_strategy="hybrid",record_databank=False))
    assert len(generated)==4 and attempted==[1,2,3]
    assert len(choices)==2
    np.testing.assert_allclose(choices[0],[.5,.5])


def test_restart_invalidates_pool_and_preserves_best(monkeypatch,fitted_model):
    """Check candidate invalidation when a random restart changes the basin.

    Force a rejection with restart_patience=1 and mock a worse restart basin.
    The second iteration must use a fresh candidate pool, while the returned
    best coordinates and energy must remain those from before the restart.
    """
    generated,_,_=patch_pool(monkeypatch,fitted_model,[-1.,5.,5.],draw=.99)
    calls=[]
    def restart(p):
        calls.append(p)
        return dimer(2.),-.1
    monkeypatch.setattr(ml,"_restart_cluster",restart)
    result=ml.ml_basin_hopping_opt(dimer(),fitted_model,problem(),BHConfig(max_iter=2,restart_patience=1),
                        MLConfig(n_pert_candidates=3,selection_strategy="greedy",record_databank=False))
    assert len(calls)==1 and len(generated)==6 and result[1]==-1.
    np.testing.assert_array_equal(result[0],dimer())


@pytest.mark.parametrize("prediction",[np.array([[.5,.5]]),np.array([[.5,np.nan],[.5,.5]]),np.array([[0.,2.],[.5,.5]])])
def test_invalid_prediction(monkeypatch,fitted_model,prediction):
    """Reject malformed or invalid predict_proba output.

    Replace only model prediction with matrices containing the wrong number
    of rows, NaN or an out-of-range probability. The optimiser must raise a
    ValueError instead of selecting candidates using invalid scores.
    """
    monkeypatch.setattr(fitted_model,"predict_proba",lambda x:prediction)
    with pytest.raises(ValueError):
        ml.ml_basin_hopping_opt(dimer(),fitted_model,problem(),BHConfig(max_iter=1),MLConfig(n_pert_candidates=2,record_databank=False))


def test_convergence_budget_and_early_stop(fitted_model):
    """Verify ML-BH convergence stopping with recording disabled.

    An initially optimal dimer requires no perturbations. An impossible
    E=-2 target must instead exhaust the configured two-iteration budget.
    Check the unsuccessful result and non-negative elapsed time.
    """
    cfg=MLConfig(n_pert_candidates=2,record_databank=False)
    result=ml.ml_bh_rec_std_clusters(dimer(2**(1/6)),fitted_model,problem(),BHConfig(max_iter=2),cfg)
    assert result[2:4]==(0,0)
    result=ml.ml_bh_rec_std_clusters(dimer(),fitted_model,problem(),BHConfig(max_iter=2),cfg,target_energy=-2.)
    assert result[2]==2 and result[1]>-2.
    assert result[-1]>=0.


# ============================================================================
# Model validation and recording policy
# ============================================================================

def test_model_requires_named_binary_features_and_verified_provenance(fitted_model,isolated_databank):
    """Enforce the model and physical-provenance contract before recording.

    Reject a fitted production-feature model without verified provenance,
    a non-XGBoost object, and an XGBoost classifier without named features.
    Then attach provenance and reject its use with a different LJ epsilon.
    None of these failures may create a training databank.
    """
    p=problem()
    cfg=MLConfig(n_pert_candidates=2)
    with pytest.raises(ValueError,match="verified"):
        ml.ml_basin_hopping_opt(dimer(),fitted_model,p,BHConfig(max_iter=1),cfg)
    with pytest.raises(TypeError):
        ml.ml_basin_hopping_opt(dimer(),object(),p,BHConfig(max_iter=1),cfg)
    unnamed=classifier().fit(np.arange(24).reshape(12,2),np.array([0,1]*6))
    with pytest.raises(ValueError,match="named DataFrame"):
        ml.ml_basin_hopping_opt(dimer(),unnamed,p,BHConfig(max_iter=1),cfg)
    mark_verified(fitted_model,p)
    with pytest.raises(ValueError,match="physical potential parameters"):
        ml.ml_basin_hopping_opt(dimer(),fitted_model,problem(epsilon=2.),BHConfig(max_iter=1),cfg)
    assert not isolated_databank.exists()


def test_recording_and_standard_reader_compatibility(monkeypatch,fitted_model,isolated_databank):
    """Verify ML trajectory persistence using the actual shared reader.

    Force one downhill accepted move and one uphill rejected move. Check the
    saved file's labels, pre-move energies, selected probabilities, strategy,
    completion flag and unspecified seed fields. This demonstrates that ML
    observations follow the same training schema as standard observations.
    """
    p=problem()
    mark_verified(fitted_model,p)
    patch_pool(monkeypatch,fitted_model,[-1.,-2.,4.],draw=.99)
    result=ml.ml_basin_hopping_opt(dimer(),fitted_model,p,BHConfig(max_iter=2),MLConfig(n_pert_candidates=3,selection_strategy="greedy"),timed=True)
    assert result[2:4]==(2,1) and 0<=result[4]<=result[5]
    path,=isolated_databank.glob("LJ2/run_*.csv")
    df=ml._read_databank_run(path,p,2,production_feature_names(p))
    assert df.success.tolist()==[1,0]
    assert df.accepted.tolist()==[True,False]
    assert df.energy_before.tolist()==[-1.,-2.]
    assert df.predicted_probability.tolist()==pytest.approx([.9,.9])
    assert df.selection_strategy.eq("greedy").all()
    assert df.run_completed.all()
    assert df.initial_seed.isna().all()
    assert df.trajectory_seed.isna().all()


def test_recording_disabled_and_research_subset(fitted_model,isolated_databank):
    """Ensure ineligible research or explicitly disabled runs do not write data.

    First disable recording for a production-feature model. Then use a
    one-feature research classifier with the default recording flag. Neither
    run may create a production databank, despite performing optimisation.
    """
    p=problem()
    ml.ml_basin_hopping_opt(dimer(),fitted_model,p,BHConfig(max_iter=1),MLConfig(n_pert_candidates=2,record_databank=False))
    research=classifier().fit(pd.DataFrame({"displacement_magnitude":np.arange(12.)}),np.array([0,1]*6))
    ml.ml_basin_hopping_opt(dimer(),research,p,BHConfig(max_iter=1),MLConfig(n_pert_candidates=2))
    assert not isolated_databank.exists()


def test_interruption_saves_partial_but_excludes_training(monkeypatch,fitted_model,isolated_databank):
    """Preserve completed observations on interruption without training on them.

    Interrupt relaxation on the second attempted move, after one observation
    has been completed. The interrupt must propagate, the partial trajectory
    must be saved as interrupted_run_*.csv with run_completed=False, and the
    training loader must find no eligible completed trajectory.
    """
    p=problem()
    mark_verified(fitted_model,p)
    patch_pool(monkeypatch,fitted_model,[-1.,-2.])
    original=ml._relax_and_evaluate
    calls=0
    def interrupt(coords,config):
        nonlocal calls
        calls+=1
        if calls==3:
            raise KeyboardInterrupt
        return original(coords,config)
    monkeypatch.setattr(ml,"_relax_and_evaluate",interrupt)
    with pytest.raises(KeyboardInterrupt):
        ml.ml_basin_hopping_opt(dimer(),fitted_model,p,BHConfig(max_iter=3),MLConfig(n_pert_candidates=3))
    path,=isolated_databank.glob("LJ2/interrupted_run_*.csv")
    df=pd.read_csv(path)
    assert len(df)==1 and not df.run_completed.any()
    assert not list(isolated_databank.rglob("run_*.csv"))
    with pytest.raises(FileNotFoundError):
        ml._load_generalised_training_data(problem(3),MLConfig())


# ============================================================================
# Generalised training, weighting and data integrity
# ============================================================================

def test_generalised_training_selection_weights_and_provenance():
    # Largest two available sizes below target 10: 8 and 5, not 2 or 10.
    """Verify cluster selection, weighting and actual XGBoost fitting.

    For target LJ10, allow two training sizes. Provide completed runs at
    LJ2, LJ5, LJ8 and LJ10, plus an interrupted LJ9 run. Only LJ5 and both
    LJ8 runs are eligible. Their aggregate weights have ratio 1:2 for a
    three-atom half-life, and equal aggregate weights for infinite half-life.
    Check mean-one normalisation, both labels, ordered features and the
    provenance written by real generalised model training.
    """
    write_run(problem(2),"small",[0,1])
    write_run(problem(5),"five",[0,1,0,1])
    write_run(problem(8),"eight_a",[0,1])
    write_run(problem(8),"eight_b",[1,0,1,0])
    write_run(problem(9),"partial",[0,1],completed=False)
    write_run(problem(10),"target",[0,1])
    target=problem(10)
    cfg=MLConfig(n_training_clusters=2)
    data=ml._load_generalised_training_data(target,cfg,half_life=3.)
    assert set(data.n_atoms)=={5,8}
    assert set(data.run_id)=={"five","eight_a","eight_b"}
    assert len(data)==10 and data.sample_weight.mean()==pytest.approx(1.)
    aggregate=data.groupby("n_atoms").sample_weight.sum()
    assert aggregate[5]/aggregate[8]==pytest.approx(.5)
    equal=ml._load_generalised_training_data(target,cfg,half_life=np.inf)
    weights=equal.groupby("n_atoms").sample_weight.sum()
    assert weights[5]==pytest.approx(weights[8])
    fitted,x,y=ml.train_generalised_model(classifier(),target,cfg,half_life=3.)
    assert list(x.columns)==production_feature_names(target) and len(x)==len(y)==10
    assert set(y)=={0,1}
    provenance=ml._get_model_provenance(fitted)
    assert provenance["training"]["verified"] is True
    assert provenance["training"]["training_cluster_sizes"]==[5,8]
    assert provenance["training"]["n_observations"]==10
    assert provenance["training"]["half_life"]==3.


@pytest.mark.parametrize("half_life",[0.,-1.,np.nan,-np.inf])
def test_invalid_half_life(half_life):
    """Reject non-positive or invalid decay scales before loading data.

    Zero, negative, NaN and negative infinity must be invalid. Positive
    infinity is separately tested as the equal-cluster-weight limit.
    """
    with pytest.raises(ValueError):
        ml._load_generalised_training_data(problem(4),MLConfig(),half_life=half_life)


def test_training_requires_both_classes():
    """Reject a training dataset containing only unsuccessful perturbations.

    Write a valid two-row trajectory with both labels equal to zero. Binary
    classification requires both classes, so training must fail explicitly.
    """
    write_run(problem(2),"only_zeros",[0,0])
    with pytest.raises(ValueError,match="both classes"):
        ml.train_generalised_model(classifier(),problem(3),MLConfig())


@pytest.mark.parametrize("column,value,match",[
    ("potential_parameters","[2.0,1.0]","physical parameters"),
    ("iteration",9,"iteration sequence"),
    ("success",3,"success labels"),
    ("run_completed",False,"Incomplete trajectory"),
    ("minimum_distance_after",np.inf,"Non-finite features"),
])
def test_corrupt_trajectory_rejected(column,value,match):
    """Reject corrupted production trajectories rather than silently training.

    Write a valid trajectory, then alter exactly one column. Test incompatible
    physical parameters, invalid iteration sequences, non-binary labels,
    incomplete flags and infinite features. Check the corresponding diagnostic.
    """
    path=write_run(problem(2),"corrupt",[0,1])
    df=pd.read_csv(path)
    df[column]=value
    df.to_csv(path,index=False)
    with pytest.raises(ValueError,match=match):
        ml._load_generalised_training_data(problem(3),MLConfig())


def test_duplicate_run_identity_rejected():
    """Detect duplicate (run_id, iteration) identities across cluster sizes.

    Write the same run identifier under LJ2 and LJ3. A model for LJ4 must
    reject the combined observations rather than count either identity twice.
    """
    write_run(problem(2),"duplicate",[0,1])
    write_run(problem(3),"duplicate",[1,0])
    with pytest.raises(ValueError,match="Duplicate trajectory observations"):
        ml._load_generalised_training_data(problem(4),MLConfig())


def test_mixed_standard_and_ml_training(fitted_model):
    # Real standard data generation plus eligible ML recording in one databank.
    """Exercise progressive learning from standard and ML-assisted trajectories.

    Generate standard LJ2 data and add a deterministic two-label fixture.
    Train a real model for LJ3, run two eligible ML-BH iterations and train-load
    for LJ4. The resulting data must include both cluster sizes and both
    standard_bh and hybrid strategy labels, with twelve observations total.
    """
    p=problem(3)
    bh.generate_data(problem(2),BHConfig(max_iter=4),n_bh_runs=2,master_seed=18)
    # Deterministic extra labels guarantee both classes in this tiny test dataset.
    write_run(problem(2),"known_labels",[0,1])
    model,_,_=ml.train_generalised_model(classifier(),p,MLConfig())
    coords=bh.random_cluster(p,seed=5)
    ml.ml_basin_hopping_opt(coords,model,p,BHConfig(max_iter=2),MLConfig(n_pert_candidates=2))
    data=ml._load_generalised_training_data(problem(4),MLConfig())
    assert set(data.n_atoms)=={2,3}
    assert set(data.selection_strategy)=={"standard_bh","hybrid"}
    assert len(data)==12


# ============================================================================
# Benchmarking and public Optimizer integration
# ============================================================================

def test_benchmark_isolation_and_outputs(fitted_model,isolated_databank,tmp_path):
    """Check ML benchmarking rejects recording and creates experiment outputs.

    First require an error when recording is enabled. Then run two short
    trials against an unreachable target with recording disabled. Verify
    seed sequence, budget, zero success rate, metadata, summary and plot,
    and confirm that no training observations are written.
    """
    with pytest.raises(ValueError,match="record_databank"):
        ml.benchmark_ml_bh(problem(),BHConfig(max_iter=1),MLConfig(),fitted_model,n_runs=1)
    df,summary=ml.benchmark_ml_bh(problem(),BHConfig(max_iter=2),MLConfig(n_pert_candidates=2,record_databank=False),fitted_model,n_runs=2,target_energy=-2.)
    assert df.seed.tolist()==[200000,200001]
    assert df.iterations.tolist()==[2,2] and not df.target_reached.any()
    assert summary["success_rate"]==0
    trajectory,=tmp_path.glob("basin_hopping_data/**/trajectories.csv")
    assert trajectory.with_name("metadata.json").exists()
    assert trajectory.with_name("summary.csv").exists()
    assert list((tmp_path/"plots").rglob("*.png"))
    assert not isolated_databank.exists()


def test_optimizer_training_and_ml_wrapper(monkeypatch):
    # Test the actual public facade, but use identity relaxation to stay fast.
    """Exercise the real public Optimizer training and optimisation methods.

    Create a tiny LJ2 training trajectory and train for LJ3 through Optimizer.
    Check that the wrapper forwards the physical parameters, training-size
    limit and half-life. Run ML-BH with explicit initial coordinates and
    identity local relaxation; verify finite (3,3) coordinates and that both
    highscore logging and databank recording are disabled. The production
    local relaxation algorithm is deliberately not being tested here.
    """
    from src.main_code.classes import Optimizer,LennardJones
    write_run(problem(2),"initial",[0,1,0,1])
    optimizer=Optimizer(LennardJones())
    model,x,y=optimizer.train_generalised_model(N_atoms=3,model=classifier(),n_training_clusters=1,half_life=2.)
    assert len(x)==len(y)==4
    provenance=ml._get_model_provenance(model)
    assert provenance["potential_parameters"]==[1.,1.]
    assert provenance["training"]["training_cluster_sizes"]==[2]
    assert provenance["training"]["half_life"]==2.
    # Only replace local relaxation wrapper, not the public ML-BH method.
    monkeypatch.setattr(optimizer,"_build_single_cluster_local_opt",lambda *a,**k:lambda coords:coords.copy())
    monkeypatch.setattr(optimizer,"_log_highscore",lambda *a,**k:pytest.fail("unexpected highscore call") if a[2] is not None else None)
    initial=np.array([[0.,0.,0.],[1.5,0.,0.],[0.,1.5,0.]])
    coords=optimizer.ml_basin_hopping(N_atoms=3,model=model,init_coords=initial,local_optimizer="lbfgs_njit",n_pert_candidates=2,max_iter=2,record_databank=False,log_info=None)
    assert coords.shape==(3,3) and np.isfinite(coords).all()
    assert not list(ml._databank_root(problem(3)).glob("LJ3/run_*.csv"))

def test_restart_patience_tracks_episode_best(monkeypatch, fitted_model):
    """Ensure ML-BH defers restarts when a restarted episode is improving.

    Begin at energy -10; reject two uphill candidates, then restart at -2.
    Improvements to -3 and -4 at iterations 3 and 4 must reset patience even
    though neither beats -10. Two further rejected moves trigger the next
    restart at iteration 6 rather than 4. Check the returned global record
    and accepted count. Reuse patch_pool to control relaxation energies and
    classifier scores without mocking acceptance or candidate-pool logic.
    Databank recording is disabled.
    """
    _, attempted, _ = patch_pool(
        monkeypatch, fitted_model,
        [-10., 10., 10., -3., -4., 10., 10., 10.],
        draw=.999999,
    )
    restarts = []

    def restart(config):
        restarts.append(len(attempted))
        return dimer(2.5), -2.

    monkeypatch.setattr(ml, "_restart_cluster", restart)

    coords, energy, n_iter, accepted, _, _ = ml.ml_basin_hopping_opt(
        dimer(), fitted_model, problem(),
        BHConfig(max_iter=7, restart_patience=2),
        MLConfig(n_pert_candidates=3, selection_strategy="greedy",
                 record_databank=False),
    )

    assert restarts == [2, 6]
    assert (energy, n_iter, accepted) == (-10., 7, 2)
    np.testing.assert_array_equal(coords, dimer())
