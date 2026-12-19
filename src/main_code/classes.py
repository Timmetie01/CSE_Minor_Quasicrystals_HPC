import numpy as np
from src.main_code import potentials_calculations
from src.main_code.local_optimizers import fire, bfgs
from src.main_code.global_optimizers import genetic_algorithm, parallel_tempering, simulated_annealing
from collections.abc import Callable
from data.data_handling import highscores

class Potential:
    """
    Represents the pair potential (wrt distance r) and its derivative.
    Use Object.potential(coords) to calculate the potential of the inputted coordinates, and Object.gradient(coords) similarly for the gradient.
    Use helper functions 'LennardJones(sigma, epsilon)', OscillatingPair(frequency, phase_shift), or RawOscillatingPair(frequency, phase_shift) to initialize easily.
    """
    def __init__(self, potential_func: Callable, potential_derivative: Callable, 
                 potential_str: str, potential_parameters: tuple, 
                 potential_func_njit: Callable | None = None, potential_derivative_njit: Callable | None = None, 
                 ):
        self.potential_func = potential_func
        self.potential_derivative = potential_derivative
        self.potential_str = potential_str
        self.potential_parameters = potential_parameters
        self.has_njit_funcs = potential_func_njit is not None and potential_derivative_njit is not None
        self.potential_func_njit = potential_func_njit
        self.potential_derivative_njit = potential_derivative_njit

    def potential(self, coords):
        return potentials_calculations.cluster_potential(coords, self.potential_func)

    def gradient(self, coords):
        return potentials_calculations.cluster_potential_gradient(coords, self.potential_derivative)

def LennardJones(epsilon=1, sigma=1) -> Potential:
    '''
    Create a Lennard-Jones potential with the given parameters.
    '''
    potential_func = potentials_calculations.make_lennard_jones_potential(epsilon, sigma)
    potential_derivative = potentials_calculations.make_lennard_jones_derivative(epsilon, sigma)
    potential_func_njit = potentials_calculations.make_lennard_jones_potential_njit(epsilon, sigma)
    potential_derivative_njit = potentials_calculations.make_lennard_jones_derivative_njit(epsilon, sigma)
    return Potential(potential_func, potential_derivative, "LJ", (epsilon, sigma), potential_func_njit, potential_derivative_njit)

def OscillatingPair(frequency=7.5, phase_shift=0.59) -> Potential:
    '''
    Create an oscillating pair potential with tapering with the given parameters.
    '''
    potential_func = potentials_calculations.make_tapered_oscillating_pair_potential(frequency, phase_shift)
    potential_derivative = potentials_calculations.make_tapered_oscillating_pair_derivative(frequency, phase_shift)
    potential_func_njit = potentials_calculations.make_tapered_oscillating_pair_potential_njit(frequency, phase_shift)
    potential_derivative_njit = potentials_calculations.make_tapered_oscillating_pair_derivative_njit(frequency, phase_shift)
    return Potential(potential_func, potential_derivative, "OP", (frequency, phase_shift), potential_func_njit, potential_derivative_njit)

def RawOscillatingPair(frequency=7.5, phase_shift=0.59) -> Potential:
    '''
    Create an oscillating pair potential without tapering with the given parameters.
    '''
    potential_func = potentials_calculations.make_oscillating_pair_potential(frequency, phase_shift)
    potential_derivative = potentials_calculations.make_oscillating_pair_derivative(frequency, phase_shift)
    potential_func_njit = potentials_calculations.make_oscillating_pair_potential_njit(frequency, phase_shift)
    potential_derivative_njit = potentials_calculations.make_oscillating_pair_derivative_njit(frequency, phase_shift)
    return Potential(potential_func, potential_derivative, "raw_OP", (frequency, phase_shift), potential_func_njit, potential_derivative_njit)


def LennardJones(epsilon: float = 1, sigma: float = 1) -> Potential:
    return Potential(
        potentials_calculations.make_lennard_jones_potential(epsilon, sigma),
        potentials_calculations.make_lennard_jones_derivative(epsilon, sigma),
        "LJ",
        (epsilon, sigma),
        potentials_calculations.make_lennard_jones_potential_njit(epsilon, sigma),
        potentials_calculations.make_lennard_jones_derivative_njit(epsilon, sigma),
    )


def OscillatingPair(frequency: float = 7.5, phase_shift: float = 0.59) -> Potential:
    return Potential(
        potentials_calculations.make_tapered_oscillating_pair_potential(frequency, phase_shift),
        potentials_calculations.make_tapered_oscillating_pair_derivative(frequency, phase_shift),
        "OP",
        (frequency, phase_shift),
        potentials_calculations.make_tapered_oscillating_pair_potential_njit(frequency, phase_shift),
        potentials_calculations.make_tapered_oscillating_pair_derivative_njit(frequency, phase_shift),
    )


def RawOscillatingPair(frequency: float, phase_shift: float) -> Potential:
    return Potential(
        potentials_calculations.make_oscillating_pair_potential(frequency, phase_shift),
        potentials_calculations.make_oscillating_pair_derivative(frequency, phase_shift),
        "raw_OP",
        (frequency, phase_shift),
        potentials_calculations.make_oscillating_pair_potential_njit(frequency, phase_shift),
        potentials_calculations.make_oscillating_pair_derivative_njit(frequency, phase_shift),
    )


class Optimizer:
    """
    Unified interface for local and global geometry optimization of atomic clusters.

    Optimizer parameters are passed via ``**kwargs`` directly to each underlying optimizer
    module so module-level defaults remain only place to set those (exceptions exist, see code below).
    """

    def __init__(self, Potential: Potential):
        """
        Initialize the Optimizer with a pair potential.

        :param Potential: Potential
            Instance of type Potential. Use helper functions such as ``LennardJones(1, 1)``
            or ``OscillatingPair(7.5, 0.59)`` to initialize.
        """
        self.potential_func = Potential.potential_func
        self.potential_derivative = Potential.potential_derivative
        self.potential_str = Potential.potential_str
        self.potential_parameters = Potential.potential_parameters
        self.has_njit_funcs = Potential.has_njit_funcs
        self.potential_func_njit = Potential.potential_func_njit
        self.potential_derivative_njit = Potential.potential_derivative_njit

    # =========================================================================
    # Local Optimizers

    def FIRE(
        self, coords: np.ndarray, **kwargs
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Minimize the potential energy of a particle cluster using the Fast Inertial
        Relaxation Engine (FIRE) algorithm.
        https://journals-aps-org.tudelft.idm.oclc.org/prl/pdf/10.1103/PhysRevLett.97.170201

        :param coords: array_like, shape (N, 3)
            Initial 3D coordinates of the N particles in the cluster.
        :param **kwargs:
            Optional keyword arguments forwarded to ``fire.FIRE``:

            - ``keep_steps`` (*bool*): If True, returns ``(opt_coords, step_arr)``.
            - ``Nmax`` (*int*): Maximum number of optimization iterations.
            - ``Nmin`` (*int*): Consecutive steps with positive power (P > 0) before accelerating.
            - ``f_inc`` (*float*): Multiplicative factor to increase time step (must be > 1).
            - ``f_dec`` (*float*): Multiplicative factor to decrease time step (must be in (0, 1)).
            - ``alpha0`` (*float*): Initial and reset velocity-mixing parameter in (0, 1].
            - ``f_alpha`` (*float*): Multiplicative decay factor for alpha in (0, 1].
            - ``err_tol`` (*float*): Convergence threshold for max absolute force component.
            - ``dt`` (*float*): Initial integration time step (max capped at ``10 * dt``).
            - ``max_step`` (*float*): Maximum allowed spatial displacement per particle per step.
        :returns: ndarray of shape (N, 3), or tuple of (ndarray, ndarray)
            Optimized 3D coordinates at a local minimum (or ``(opt_coords, step_arr)`` if ``keep_steps=True``).
        """
        return fire.FIRE(coords, self.potential_derivative, **kwargs)

    def BFGS(
        self, coords: np.ndarray, **kwargs
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Minimize the potential energy of a particle cluster using the Broyden-Fletcher-
        Goldfarb-Shanno (BFGS) quasi-Newton algorithm with Armijo backtracking and
        quadratic interpolation line search.
        https://doi.org/10.1007/978-0-387-40065-5

        :param coords: array_like, shape (N, 3)
            Initial 3D coordinates of the N particles in the cluster.
        :param **kwargs:
            Optional keyword arguments forwarded to ``bfgs.BFGS``:

            - ``tol`` (*float*): Convergence threshold for max absolute gradient component.
            - ``max_iter`` (*int*): Maximum number of BFGS optimization iterations.
            - ``max_step`` (*float*): Maximum allowed spatial displacement per particle per step.
            - ``keep_steps`` (*bool*): If True, returns ``(opt_coords, step_list)``.
            - ``print_convergence`` (*bool*): If True, prints convergence status or non-convergence warning.
        :returns: ndarray of shape (N, 3), or tuple of (ndarray, ndarray)
            Optimized 3D coordinates at a local minimum (or ``(opt_coords, step_list)`` if ``keep_steps=True``).
        """
        return bfgs.BFGS(
            coords, self.potential_derivative, self.potential_func, **kwargs
        )

    def LBFGS(
        self, coords: np.ndarray, **kwargs
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        Minimize the potential energy of an atomic cluster using the Limited-Memory
        Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) algorithm with two-loop recursion,
        quadratic-interpolated Armijo backtracking, and per-atom step capping.
        https://doi.org/10.1007/978-0-387-40065-5

        :param coords: array_like, shape (N, 3)
            Initial 3D coordinates of the N particles in the cluster.
        :param **kwargs:
            Optional keyword arguments forwarded to ``bfgs.LBFGS``:

            - ``tol`` (*float*): Convergence threshold for max absolute gradient component.
            - ``max_iter`` (*int*): Maximum number of L-BFGS optimization iterations.
            - ``max_step`` (*float*): Maximum allowed spatial displacement per particle per step.
            - ``m`` (*int*): Number of past curvature pairs ``(s, y)`` retained in history.
            - ``keep_steps`` (*bool*): If True, returns ``(opt_coords, step_list)``.
            - ``print_convergence`` (*bool*): If True, prints convergence status or non-convergence warning.
        :returns: ndarray of shape (N, 3), or tuple of (ndarray, ndarray)
            Optimized 3D coordinates at a local minimum (or ``(opt_coords, step_list)`` if ``keep_steps=True``).
        """
        return bfgs.LBFGS(
            coords, self.potential_derivative, self.potential_func, **kwargs
        )

    def LBFGS_njit(self, coords: np.ndarray, **kwargs):
        """
        Minimize the potential energy of an atomic cluster using Numba-compiled L-BFGS.

        :param coords: array_like, shape (N, 3)
            Initial 3D coordinates of the N particles in the cluster.
        :param **kwargs:
            Optional keyword arguments forwarded to ``bfgs.lbfgs_njit``:

            - ``tol`` (*float*): Convergence threshold for max absolute gradient component.
            - ``max_iter`` (*int*): Maximum number of L-BFGS optimization iterations.
            - ``max_step`` (*float*): Maximum allowed spatial displacement per particle per step.
            - ``m`` (*int*): Number of past curvature pairs ``(s, y)`` retained in history.
        :returns: tuple of (ndarray, float, int, bool)
            ``(opt_coords, opt_energy, n_iter, converged)`` at the local minimum.
        """
        if not self.has_njit_funcs:
            raise ValueError(
                f"Potential '{self.potential_str}' does not define njit potential functions."
            )
        return bfgs.lbfgs_njit(
            coords, self.potential_derivative_njit, self.potential_func_njit, **kwargs
        )

    # =========================================================================
    # Internal Helpers

    def _resolve_local_opt(self, local_optimizer: str | Callable) -> Callable:
        """Resolve string names ('FIRE', 'BFGS', 'LBFGS', 'lbfgs_njit') to module functions."""
        if isinstance(local_optimizer, str):
            mapping = {
                "fire": fire.FIRE,
                "bfgs": bfgs.BFGS,
                "lbfgs": bfgs.LBFGS,
                "lbfgs_njit": bfgs.lbfgs_njit,
            }
            key = local_optimizer.lower()
            if key not in mapping:
                raise ValueError(
                    f"Unknown local_optimizer '{local_optimizer}'. Expected one of {list(mapping)} or a callable."
                )
            return mapping[key]
        return local_optimizer

    def _build_single_cluster_local_opt(
        self,
        local_optimizer: str | Callable,
        local_optimizer_kwargs: dict | None = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """
        Normalize any local optimizer into a uniform ``opt(coords) -> opt_coords`` callable,
        forwarding ``local_optimizer_kwargs`` and suppressing repetitive convergence prints
        inside global loops unless explicitly enabled.
        """
        func = self._resolve_local_opt(local_optimizer)
        kwargs = dict(local_optimizer_kwargs or {})

        if func in (bfgs.BFGS, bfgs.LBFGS):
            kwargs.setdefault("print_convergence", False)
            return lambda coords: func(
                coords, self.potential_derivative, self.potential_func, **kwargs
            )
        elif func is bfgs.lbfgs_njit:
            if not self.has_njit_funcs:
                raise ValueError(
                    f"Potential '{self.potential_str}' does not define njit potential functions."
                )
            return lambda coords: func(
                coords, self.potential_derivative_njit, self.potential_func_njit, **kwargs
            )[0]
        return lambda coords: func(coords, self.potential_derivative, **kwargs)

    def _log_highscore(
        self, opt_coords: np.ndarray, method_name: str, log_info: str | None = ""
    ) -> None:
        """Record global optimization results to highscores unless ``log_info`` is None. To print no additional information but log highscores, use an empty string. """
        if log_info is not None:
            highscores(
                opt_coords,
                method_name,
                self.potential_str,
                self.potential_parameters,
                log_info,
            )

    # =========================================================================
    # Global Optimizers

    def basin_hopping(
        self,
        N_atoms: int,
        local_optimizer: str | Callable = bfgs.lbfgs_njit,
        log_info: str | None = "",
        **kwargs,
    ) -> np.ndarray:
        """
        Perform global geometry optimization of a particle cluster using the
        Basin-Hopping algorithm with Metropolis acceptance.

        :param N_atoms: int
            Number of particles in the cluster (ignored if ``init_coords`` is provided).
        :param local_optimizer: callable or {"FIRE", "BFGS", "LBFGS", "lbfgs_njit"}, optional
            Local minimizer applied after each perturbation. Default is ``bfgs.LBFGS``.
        :param log_info: str or None, optional
            Metadata string logged to ``highscores``. Set to None to disable logging.
            Default is ``""``.
        :param **kwargs:
            Optional keyword arguments forwarded to ``basin_hopping.basin_hopping`` and setup:

            - ``init_coords`` (*array_like, shape (N_atoms, 3)*): Custom initial coordinates.
            - ``local_optimizer_kwargs`` (*dict*): Extra keyword arguments forwarded to ``local_optimizer``.
            - ``beta`` (*float*): Inverse temperature ``1 / (k_B * T)`` in the Metropolis criterion.
            - ``max_iter`` (*int*): Maximum number of basin-hopping iterations.
            - ``perturbation_type`` (*str*): Perturbation method (e.g. ``"random"``).
            - ``delta`` (*float*): Maximum Cartesian displacement for random perturbations.
        :returns: ndarray, shape (N_atoms, 3)
            Coordinates of the lowest-energy configuration found.
        """
        from src.main_code.global_optimizers.basin_hopping_library import basin_hopping

        init_coords = kwargs.pop("init_coords", None)
        local_optimizer_kwargs = kwargs.pop("local_optimizer_kwargs", None)

        coords = (
            np.random.random((N_atoms, 3)) * (2 * N_atoms ** (1 / 3))
            if init_coords is None
            else np.asarray(init_coords, dtype=float)
        )
        opt_wrapper = self._build_single_cluster_local_opt(
            local_optimizer, local_optimizer_kwargs
        )

        opt_coords, _, _, _, _, _ = basin_hopping.basin_hopping_opt(
            coords, self.potential_func, opt_wrapper, **kwargs
        )
        self._log_highscore(opt_coords, "basin_hopping", log_info)
        return opt_coords

    def xgb_basin_hopping(
        self,
        N_atoms: int,
        model=None,
        local_optimizer: str | Callable = bfgs.lbfgs_njit,
        log_info: str | None = "",
        **kwargs,
    ) -> np.ndarray:
        raise NotImplementedError("XGBoost-assisted basin-hopping is not yet verifyably implemented in its current form.")
        """
        Perform global geometry optimization of a particle cluster using XGBoost-assisted
        Basin-Hopping with probability-weighted candidate selection and Metropolis acceptance.

        :param N_atoms: int
            Number of particles in the cluster (ignored if ``init_coords`` is provided).
        :param model: XGBClassifier or None, optional
            Pre-trained binary XGBoost classifier predicting perturbation success probabilities.
            If ``None``, trains a new model automatically via ``xgb_basin_hopping.train_xgb_model``
            (requires ``n_bh_runs`` in ``**kwargs``, default 40).
        :param local_optimizer: callable or {"FIRE", "BFGS", "LBFGS", "lbfgs_njit"}, optional
            Local minimizer applied to each selected candidate. Default is ``bfgs.LBFGS``.
        :param log_info: str or None, optional
            Metadata string logged to ``highscores``. Set to None to disable logging.
            Default is ``""``.
        :param **kwargs:
            Optional keyword arguments forwarded to ``xgb_basin_hopping_opt`` and setup:

            - ``init_coords`` (*array_like, shape (N_atoms, 3)*): Custom initial coordinates.
              If omitted, generated via ``xgb_basin_hopping.random_cluster``.
            - ``local_optimizer_kwargs`` (*dict*): Extra keyword arguments forwarded to ``local_optimizer``.
            - ``beta`` (*float*): Inverse temperature ``1 / (k_B * T)`` in the Metropolis criterion.
            - ``max_iter`` (*int*): Number of basin-hopping iterations to perform.
            - ``delta`` (*float*): Maximum Cartesian displacement for random perturbations.
            - ``n_pert_candidates`` (*int*): Number of random perturbation candidates evaluated per step.
            - ``timed`` (*bool*): Whether to measure runtime metrics internally.
            - ``characteristic_distance`` (*float*): Preferred interatomic distance for ``random_cluster``.
            - ``density`` (*float*): Dimensionless atomic density for ``random_cluster``.
            - ``min_separation`` (*float*): Minimum separation fraction for ``random_cluster``.
            - ``seed`` (*int or None*): Random seed for ``random_cluster``.
            - ``n_bh_runs`` (*int*): Number of training runs if ``model is None`` (default 40).
            - ``train_kwargs`` (*dict*): Extra keyword arguments forwarded to ``train_xgb_model`` when ``model is None``.
        :returns: ndarray, shape (N_atoms, 3)
            Coordinates of the lowest-energy configuration found.
        """
        from src.main_code.global_optimizers.basin_hopping_library import xgb_assisted_bh
        init_coords = kwargs.pop("init_coords", None)
        local_optimizer_kwargs = kwargs.pop("local_optimizer_kwargs", None)

        cluster_kwargs = {
            k: kwargs.pop(k)
            for k in ("characteristic_distance", "density", "min_separation", "seed")
            if k in kwargs
        }
        n_bh_runs = kwargs.pop("n_bh_runs", 40)
        train_kwargs = kwargs.pop("train_kwargs", None) or {}

        if model is None:
            model, _, _, _, _ = xgb_assisted_bh.train_xgb_model(
                n_atoms=N_atoms,
                n_bh_runs=n_bh_runs,
                **train_kwargs,
            )

        coords = (
            xgb_assisted_bh.random_cluster(N_atoms, **cluster_kwargs)
            if init_coords is None
            else np.asarray(init_coords, dtype=float)
        )

        opt_wrapper = self._build_single_cluster_local_opt(
            local_optimizer, local_optimizer_kwargs
        )

        opt_coords, _, _, _, _, _ = xgb_assisted_bh.xgb_basin_hopping_opt(
            input_coords=coords,
            model=model,
            potential_function=self.potential_func,
            local_optimizer_wrapper=opt_wrapper,
            **kwargs,
        )

        self._log_highscore(opt_coords, "basin_hopping_xgb", log_info)
        return opt_coords

    def genetic_algorithm(
        self,
        N_atoms: int,
        local_optimizer: str | Callable = bfgs.lbfgs_njit,
        log_info: str | None = "",
        **kwargs,
    ) -> np.ndarray:
        """
        Perform global geometry optimization of a particle cluster using a Genetic Algorithm
        with truncation selection, cut-and-splice crossover, random displacement mutation,
        and local relaxation.

        :param N_atoms: int
            Number of particles per cluster.
        :param local_optimizer: callable or {"FIRE", "BFGS", "LBFGS", "lbfgs_njit"}, optional
            Local minimizer used to relax initial and offspring clusters. Default is ``bfgs.LBFGS``.
        :param log_info: str or None, optional
            Metadata string logged to ``highscores``. Set to None to disable logging.
            Default is ``""``.
        :param **kwargs:
            Optional keyword arguments forwarded to ``genetic_algorithm.GA`` and operator builders:
        - ``Pop_size`` (*int*): Number of clusters in the population (default 100).
        - ``number_of_iterations`` (*int*): Number of generations to evolve.
        - ``elitism`` (*int*): Number of lowest-energy clusters copied unchanged to the next generation.
        - ``cutoff_perc`` (*float*): Fraction of highest-energy individuals removed in truncation selection.
        - ``max_attempts`` (*int*): Maximum random cutting planes attempted in cut-and-splice crossover.
        - ``mutation_prob`` (*float*): Probability in ``[0, 1]`` that an offspring mutates.
        - ``max_frac`` (*float*): Maximum atomic displacement fraction during mutation.
        - ``cube_length`` (*float*): Bounding cube side length for initial random clusters.
        - ``seed`` (*int or None*): Random seed for reproducible selection, crossover, and mutation.
        - ``local_optimizer_kwargs`` (*dict*): Extra keyword arguments forwarded to ``local_optimizer``.
        :returns: ndarray, shape (N_atoms, 3)
            Coordinates of the lowest-energy cluster in the final population.
        """
        Pop_size = kwargs.pop("Pop_size", 100)
        local_optimizer_kwargs = kwargs.pop("local_optimizer_kwargs", None)
        cutoff_perc = kwargs.pop("cutoff_perc", 0.5)
        max_attempts = kwargs.pop("max_attempts", 1000)
        mutation_prob = kwargs.pop("mutation_prob", 0.5)
        max_frac = kwargs.pop("max_frac", 0.25)
        cube_length = kwargs.pop("cube_length", N_atoms ** (1 / 3))
        rng = np.random.default_rng(kwargs.pop("seed", None))

        initial_population = genetic_algorithm.rcube_initial_population(
            Pop_size, N_atoms, cube_length, rng=rng
        )

        selection = genetic_algorithm.make_callables(
            genetic_algorithm.truncation_selection,
            potential_func=self.potential_func,
            cutoff_perc=cutoff_perc,
            rng=rng,
        )
        crossover = genetic_algorithm.make_callables(
            genetic_algorithm.cut_splice,
            max_attempts=max_attempts,
            rng=rng,
        )
        mutation = genetic_algorithm.make_callables(
            genetic_algorithm.CDO,
            rng=rng,
            prob=mutation_prob,
            max_frac=max_frac,
        )

        single_opt = self._build_single_cluster_local_opt(
            local_optimizer, local_optimizer_kwargs
        )
        pop_local_optimizer = genetic_algorithm.make_callables(
            single_opt
        )

        coord_arr = genetic_algorithm.GA(
            initial_population, selection, crossover, mutation, pop_local_optimizer, **kwargs
        )
        opt_coords = min(
            coord_arr,
            key=lambda c: potentials_calculations.cluster_potential(c, self.potential_func),
        )
        self._log_highscore(opt_coords, "genetic_algorithm", log_info)
        return opt_coords

    def parallel_tempering(
        self,
        N_atoms: int,
        local_optimizer: str | Callable = bfgs.lbfgs_njit,
        log_info: str | None = "",
        **kwargs,
    ) -> np.ndarray:
        """
        Perform global geometry optimization of a particle cluster using adaptive
        Parallel Tempering (Replica Exchange) Monte Carlo.

        :param N_atoms: int
            Number of particles in the cluster.
        :param local_optimizer: callable or {"FIRE", "BFGS", "LBFGS", "lbfgs_njit"}, optional
            Local minimizer used when ``quench=True``. Default is ``bfgs.LBFGS``.
        :param log_info: str or None, optional
            Metadata string logged to ``highscores``. Set to None to disable logging.
            Default is ``""``.
        :param **kwargs:
            Optional keyword arguments forwarded to ``parallel_tempering.parallel_tempering_run`` and setup:

            - ``M`` (*int*): Number of temperature replicas (default 10).
            - ``temps`` (*array_like, shape (M,)*): Custom strictly increasing temperature ladder.
            - ``T_min`` (*float*): Lowest anchor temperature when generating automatic ladder (default 0.04).
            - ``T_max`` (*float*): Highest initial temperature when generating automatic ladder (default 0.50).
            - ``deltas`` (*array_like, shape (M,)*): Custom max single-atom MC step sizes per slot.
            - ``d_ref`` (*float*): Reference step size at ``T_ref`` when generating ``deltas`` (default 0.08).
            - ``T_ref`` (*float*): Reference temperature for ``d_ref`` (default 0.05).
            - ``R_c`` (*float*): Confining spherical radius of the cluster (default 5.0).
            - ``swap_every`` (*int*): Frequency (in sweeps) of replica swap and ladder update attempts.
            - ``N_sweeps`` (*int*): Total Monte Carlo sweeps per replica (default ``10 * N_atoms ** 2``).
            - ``quench`` (*bool*): If True, locally minimizes the best structure at the end (default False).
            - ``local_optimizer_kwargs`` (*dict*): Extra keyword arguments forwarded to ``local_optimizer``.
        :returns: ndarray, shape (N_atoms, 3)
            Coordinates of the lowest-energy configuration found.
        """
        M = kwargs.pop("M", 10)
        R_c = kwargs.pop("R_c", 5.0)
        T_min = kwargs.pop("T_min", 0.04)
        T_max = kwargs.pop("T_max", 0.50)
        d_ref = kwargs.pop("d_ref", 0.08)
        T_ref = kwargs.pop("T_ref", 0.05)
        swap_every = T_ref = kwargs.pop("swap_every", 5)
        quench = kwargs.pop("quench", False)
        local_optimizer_kwargs = kwargs.pop("local_optimizer_kwargs", None)
        temps = kwargs.pop("temps", np.geomspace(T_min, T_max, M))
        deltas = kwargs.pop(
            "deltas", parallel_tempering.make_deltas(temps, d_ref=d_ref, T_ref=T_ref)
        )
        kwargs.setdefault("N_sweeps", 10 * (N_atoms ** 2))

        cluster_pot_fn = lambda coords: potentials_calculations.cluster_potential(
            coords, self.potential_func
        )
        energies, coords = parallel_tempering.make_start(N_atoms, M, R_c, cluster_pot_fn)

        _, opt_coords = parallel_tempering.parallel_tempering_run(
            coords,
            energies,
            M=M,
            temps=temps,
            deltas=deltas,
            R_c=R_c,
            potential_func=self.potential_func,
            swap_every=swap_every,
            **kwargs,
        )

        if quench:
            opt_wrapper = self._build_single_cluster_local_opt(
                local_optimizer, local_optimizer_kwargs
            )
            opt_coords = opt_wrapper(opt_coords)

        self._log_highscore(opt_coords, "parallel_tempering", log_info)
        return opt_coords

    def parallel_tempering_numba(
        self,
        N_atoms: int,
        local_optimisor_njit: Callable = bfgs.lbfgs_njit,
        log_info: str | None = "",
        **kwargs,
    ) -> np.ndarray:
        """
        Perform global geometry optimization of a particle cluster using Numba-accelerated
        adaptive Parallel Tempering (Replica Exchange) Monte Carlo with periodic L-BFGS quenching.

        :param N_atoms: int
            Number of particles in the cluster.
        :param local_optimisor_njit: callable, optional
            Numba-compiled local optimizer used for quenching replicas. Default is ``bfgs.lbfgs_njit``.
        :param log_info: str or None, optional
            Metadata string logged to ``highscores``. Set to None to disable logging.
            Default is ``""``.
        :param **kwargs:
            Optional keyword arguments forwarded to ``parallel_tempering_numba.parallel_tempering_run`` and setup:

            - ``M`` (*int*): Number of replicas (default ``max(6, round(3 * sqrt(N_atoms)))``).
            - ``temps`` (*array_like, shape (M,)*): Strictly increasing temperature ladder on ``[T_min, T_max]``.
            - ``T_min`` (*float*): Fixed lowest temperature endpoint (default 0.04).
            - ``T_max`` (*float*): Fixed highest temperature endpoint (default 0.50).
            - ``rho_bounds`` (*tuple[float, float]*): Bounds on log temperature spacings (default ``(-10.0, 10.0)``).
            - ``deltas`` (*array_like, shape (M,)*): Initial max MC displacement per temperature slot.
            - ``d_ref`` (*float*): Reference step size at ``T_ref`` when generating ``deltas`` (default 0.08).
            - ``T_ref`` (*float*): Reference temperature for ``d_ref`` (default ``temps[0]``).
            - ``d_min`` (*float*): Minimum allowed MC step size during adaptation (default 1e-4).
            - ``d_max`` (*float*): Maximum allowed MC step size during adaptation (default ``R_c``).
            - ``R_c`` (*float*): Confining spherical radius (default ``round(1.3 * N_atoms ** (1/3), 2)``).
            - ``swap_every`` (*int*): Sweeps between adjacent swap and adaptation attempts (default 3).
            - ``target_accept_rate`` (*float*): Target MC step acceptance rate in ``(0, 1)`` (default 0.234).
            - ``gamma_scale`` (*float*): Initial Robbins-Monro gain ``a`` (default 0.5).
            - ``gamma_offset`` (*float*): Robbins-Monro stabilization offset ``n_0`` (default 50.0).
            - ``gamma_decay`` (*float*): Robbins-Monro decay exponent in ``(0.5, 1.0]`` (default 0.6).
            - ``quench_every`` (*int or None*): Sweeps between periodic quenches (default ``40 * N_atoms``).
            - ``quench_lowest_n`` (*int*): Lowest-temperature slots quenched per event (default ``max(2, round(0.35 * M))``).
            - ``N_sweeps`` (*int*): Total MC sweeps per replica (default ``100 * N_atoms ** 2``).
            - ``print_progress`` (*bool*): If True, prints progress every 100 sweeps (default False).
            - ``adapt_fraction`` (*float*): Fraction in ``[0, 1]`` of sweeps with active adaptation (default 1.0).
            - ``potential_func_njit`` (*callable*): Custom Numba-compiled pair potential ``V(r)``.
            - ``potential_derivative_njit`` (*callable*): Custom Numba-compiled derivative ``dV/dr``.
        :returns: ndarray, shape (N_atoms, 3)
            Coordinates of the lowest-energy quenched configuration found.
        """
        from src.main_code.global_optimizers import parallel_tempering_numba

        potential_func_njit = kwargs.pop("potential_func_njit", self.potential_func_njit)
        potential_derivative_njit = kwargs.pop(
            "potential_derivative_njit", self.potential_derivative_njit
        )
        if potential_func_njit is None or potential_derivative_njit is None:
            raise ValueError(
                f"Potential '{self.potential_str}' does not define njit potential functions."
            )

        M = kwargs.pop("M", max(6, int(round(3.0 * np.sqrt(N_atoms)))))
        R_c = kwargs.pop("R_c", round(1.3 * (N_atoms ** (1.0 / 3.0)), 2))
        T_min = kwargs.pop("T_min", 0.04)
        T_max = kwargs.pop("T_max", 0.50)
        d_ref = kwargs.pop("d_ref", 0.08)
        temps = kwargs.pop("temps", np.geomspace(T_min, T_max, M))
        T_ref = kwargs.pop("T_ref", float(temps[0]))
        deltas = kwargs.pop(
            "deltas", parallel_tempering_numba.make_deltas(temps, d_ref, T_ref)
        )

        kwargs.setdefault("rho_bounds", (-10.0, 10.0))
        kwargs.setdefault("d_min", 1e-4)
        kwargs.setdefault("d_max", R_c)
        kwargs.setdefault("swap_every", 3)
        kwargs.setdefault("target_accept_rate", 0.234)
        kwargs.setdefault("gamma_scale", 0.5)
        kwargs.setdefault("gamma_offset", 50.0)
        kwargs.setdefault("gamma_decay", 0.6)
        kwargs.setdefault("quench_every", 40 * N_atoms)
        kwargs.setdefault("quench_lowest_n", max(2, int(round(0.35 * M))))
        kwargs.setdefault("N_sweeps", 100 * (N_atoms ** 2))
        kwargs.setdefault("print_progress", False)
        kwargs.setdefault("adapt_fraction", 1.0)
        kwargs.setdefault("print_diagnostics", False)

        cluster_pot_fn = lambda coords: potentials_calculations.cluster_potential(
            coords, self.potential_func
        )
        energies, coords = parallel_tempering_numba.make_start(N_atoms, M, R_c, cluster_pot_fn)

        _, opt_coords, _ = parallel_tempering_numba.parallel_tempering_run(
            coords,
            energies,
            M=M,
            temps=temps,
            deltas=deltas,
            R_c=R_c,
            potential_func_njit=potential_func_njit,
            potential_derivative_njit=potential_derivative_njit,
            local_optimisor_njit=local_optimisor_njit,
            **kwargs,
        )

        self._log_highscore(opt_coords, "parallel_tempering_numba", log_info)
        return opt_coords

    def simulated_annealing(
        self,
        N_atoms: int,
        local_optimizer: str | Callable = bfgs.lbfgs_njit,
        log_info: str | None = "",
        **kwargs,
    ) -> np.ndarray:
        """
        Perform global geometry optimization of a particle cluster using Simulated
        Annealing with adaptive step sizes, followed by local minimization.

        :param N_atoms: int
            Number of particles in the cluster.
        :param local_optimizer: callable or {"FIRE", "BFGS", "LBFGS", "lbfgs_njit"}, optional
            Local minimizer used to relax the final annealed structure. Default is ``bfgs.LBFGS``.
        :param log_info: str or None, optional
            Metadata string logged to ``highscores``. Set to None to disable logging.
            Default is ``""``.
        :param **kwargs:
            Optional keyword arguments forwarded to ``simulated_annealing.simulated_annealing``:

            - ``local_optimizer_kwargs`` (*dict*): Extra keyword arguments forwarded to ``local_optimizer``.
            - ``T_start`` (*float*): Initial temperature in reduced units.
            - ``T_end`` (*float*): Final temperature in reduced units.
            - ``steps_per_atom`` (*int*): Monte Carlo moves per atom (total moves = ``steps_per_atom * N_atoms``).
            - ``step_size`` (*float*): Initial maximum Cartesian displacement per move.
            - ``radius`` (*float or None*): Radius of the confining sphere.
            - ``target_acceptance`` (*float*): Target Metropolis acceptance fraction for step-size adaptation.
            - ``adapt_every`` (*int*): Number of Monte Carlo moves between step-size adjustments.
            - ``seed`` (*int or None*): Seed for the random number generator.
        :returns: ndarray, shape (N_atoms, 3)
            Locally minimized coordinates of the final annealed cluster.
        """
        local_optimizer_kwargs = kwargs.pop("local_optimizer_kwargs", None)
        single_opt = self._build_single_cluster_local_opt(
            local_optimizer, local_optimizer_kwargs
        )
        sa_local_opt = lambda coords, _dv, **kw: single_opt(coords)

        opt_coords, _ = simulated_annealing.simulated_annealing(
            N_atoms,
            self.potential_func,
            self.potential_derivative,
            local_optimizer=sa_local_opt,
            local_optimizer_kwargs=None,
            **kwargs,
        )

        self._log_highscore(opt_coords, "simulated_annealing", log_info)
        return opt_coords

if __name__ == "__main__":
    from data.data_handling import read_LJwales_data
    import pytest
    N_atoms = 10

    Pot = LennardJones()
    optcoords = read_LJwales_data(N_atoms)
    globopt = Optimizer(Pot)


    #print(Pot.potential(globopt.basin_hopping(N_atoms)) == pytest.approx(Pot.potential(optcoords)))
    print(Pot.potential(globopt.genetic_algorithm(N_atoms, Pop_size=50)) == pytest.approx(Pot.potential(optcoords)))
    print(Pot.potential(globopt.parallel_tempering(N_atoms)) == pytest.approx(Pot.potential(optcoords)))
    print(Pot.potential(globopt.parallel_tempering_numba(N_atoms)) == pytest.approx(Pot.potential(optcoords)))
    print(Pot.potential(globopt.simulated_annealing(N_atoms)) == pytest.approx(Pot.potential(optcoords)))



