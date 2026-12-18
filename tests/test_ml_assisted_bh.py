"""
Tests for the Random Forest and XGBoost-assisted basin-hopping algorithms.

This test suite verifies:
    - Basic numerical correctness of ML-assisted basin hopping.
    - Consistency between returned configurations and energies.
    - Correct iteration counting and timing.
    - Preservation of original input coordinates.
    - Uniform candidate selection fallback when all predicted
      success probabilities are zero.
    - Validation of perturbation candidate counts.
    - Validation of classifier classes.

Dummy classifiers are used to isolate the optimization algorithms
from the training and predictive performance of the ML models.
"""

import numpy as np
import pytest

from src.main_code.global_optimizers.basin_hopping_library import rf_assisted_bh as rf
from src.main_code.global_optimizers.basin_hopping_library import xgb_assisted_bh as xgb
from src.main_code import potentials_calculations as pot
from src.main_code.local_optimizers.bfgs import LBFGS


class DummyModel:
    """
    Dummy binary classifier that returns a constant probability
    of success for every perturbation candidate.

    :param probability: float
        Predicted probability of a successful perturbation.
    """

    classes_ = np.array([0, 1])

    def __init__(self, probability=0.5):
        self.probability = probability

    def predict_proba(self, X):
        """
        Returns an array of shape (n_candidates, 2), containing
        the probabilities of failure and success.
        """

        return np.tile(
            [1 - self.probability, self.probability],
            (len(X), 1)
        )


@pytest.mark.parametrize(
    "optimizer",
    [
        rf.rf_basin_hopping_opt,
        xgb.xgb_basin_hopping_opt
    ]
)
@pytest.mark.parametrize("probability", [0.5, 0.0])
def test_ml_basin_hopping_lj4(optimizer, probability):
    """
    Tests whether ML-assisted basin hopping recovers the known
    global minimum of an LJ4 cluster.

    Two probability scenarios are considered:
        - Equal positive probabilities for all candidates.
        - Zero probabilities for all candidates, requiring
          uniform candidate selection as a fallback.

    Verifies numerical correctness, iteration counts, input
    preservation and execution timing.
    """

    np.random.seed(42)

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.2, 0.0],
        [0.5, 0.3, 0.3]
    ])

    original_coords = initial_coords.copy()

    model = DummyModel(probability)

    max_iter = 20

    # Disable convergence messages from the local optimizer
    def local_optimizer(coords):
        return LBFGS(coords, print_convergence=False)

    best_coords, best_energy, iterations, accepted_moves, time_to_best, total_time = (
        optimizer(
            input_coords=initial_coords,
            model=model,
            potential_function=pot.lennard_jones_potential,
            potential_derivative_function=pot.lennard_jones_derivative,
            local_optimizer_wrapper=local_optimizer,
            beta=1.0,
            max_iter=max_iter,
            delta=1.0,
            n_pert_candidates=5,
            timed=True
        )
    )

    # Check recovery of the known LJ4 global minimum
    assert np.isclose(best_energy, -6.0, atol=1e-2, rtol=0)

    # Check dimensions and finite coordinate values
    assert best_coords.shape == initial_coords.shape
    assert np.all(np.isfinite(best_coords))

    # Check consistency between returned coordinates and energy
    assert np.isclose(
        best_energy,
        pot.cluster_potential(
            best_coords,
            pot.lennard_jones_potential
        ),
        atol=1e-6,
        rtol=0
    )

    # Check iteration and acceptance counts
    assert iterations == max_iter
    assert 0 <= accepted_moves <= iterations

    # Check that original coordinates remain unchanged
    assert np.array_equal(initial_coords, original_coords)

    # Check timing functionality
    assert time_to_best is not None
    assert total_time is not None
    assert np.isfinite(time_to_best)
    assert np.isfinite(total_time)
    assert 0 < time_to_best <= total_time


@pytest.mark.parametrize(
    "optimizer",
    [
        rf.rf_basin_hopping_opt,
        xgb.xgb_basin_hopping_opt
    ]
)
def test_invalid_candidate_count(optimizer):
    """
    Tests validation of the number of perturbation candidates.

    The number of candidates must be a positive integer.
    Non-positive values must raise ValueError, while unsupported
    data types must raise TypeError.
    """

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.2, 0.0]
    ])

    model = DummyModel()

    # Zero candidates
    with pytest.raises(ValueError):
        optimizer(
            input_coords=initial_coords,
            model=model,
            n_pert_candidates=0
        )

    # Negative number of candidates
    with pytest.raises(ValueError):
        optimizer(
            input_coords=initial_coords,
            model=model,
            n_pert_candidates=-5
        )

    # Non-integer number of candidates
    with pytest.raises(TypeError):
        optimizer(
            input_coords=initial_coords,
            model=model,
            n_pert_candidates=2.5
        )


@pytest.mark.parametrize(
    "optimizer",
    [
        rf.rf_basin_hopping_opt,
        xgb.xgb_basin_hopping_opt
    ]
)
def test_invalid_model_classes(optimizer):
    """
    Tests whether the optimizer rejects classifiers that do not
    use the required binary class labels 0 and 1.

    A ValueError must be raised before optimization begins.
    """

    initial_coords = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 1.2, 0.0]
    ])

    model = DummyModel()

    # Assign unsupported class labels
    model.classes_ = np.array([1, 2])

    with pytest.raises(ValueError):
        optimizer(
            input_coords=initial_coords,
            model=model,
            max_iter=10
        )
