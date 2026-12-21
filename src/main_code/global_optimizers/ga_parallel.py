#Selection method in sequential implementation
#https://tudelft.on.worldcat.org/search/detail/4641639436?queryString=Molecular%20Geometry%20Optimization%20with%20a%20Genetic%20Algorithm&bookReviews=off&newsArticles=off&idDetect=true&citeDetect=true&clusterResults=false&groupVariantRecords=true

#Parallelism, elitism, diversity preservation
#https://tudelft.on.worldcat.org/search/detail/4658190018?queryString=Evolving%20better%20nanoparticles%3A%20Genetic%20algorithms%20for%20optimising%20cluster%20geometries&bookReviews=off&newsArticles=off&idDetect=true&citeDetect=true&clusterResults=false&groupVariantRecords=true

#Different selection method, potentially more useful
#https://tudelft.on.worldcat.org/search/detail/5156161971?queryString=%22Global%20cluster%20geometry%20optimization%20by%20a%20phenotype%20algorithm%20with%20niches%3A%20location%20of%20elusive%20minima%2C%20and%20low-order%20scaling%20with%20cluster%20size&idDetect=true&citeDetect=true&clusterResults=false&groupVariantRecords=true&newsArticles=off&bookReviews=off

#Parallelization method (to be used?)
#https://tudelft.on.worldcat.org/search/detail/110600433?queryString=Larger%20water%20clusters%20with%20edges%20and%20corners%20on%20their%20way%20to%20ice%3A%20Structural%20trends%20elucidated%20with%20an%20improved%20parallel%20evolutionary%20algorithm

#From profiling the initial GA implementation it becomes apparent that ~94% of time is spent running the local optimizer.



#========================================================================================================================
#========================================================================================================================
#Warning: The program requires parallelism using mpi and can not be started w/o using the following line in the terminal:
#             mpiexec -n 8 "C:\Program Files\Python313\python.exe" -m src.main_code.global_optimizers.ga_parallel
#==================== Replace Python interpreter if required. replace 8 by your device's core count. ====================
#========================================================================================================================
#========================================================================================================================




import os
from datetime import datetime
import sys
import numpy as np, time as t
from mpi4py import MPI
from src.main_code.global_optimizers.genetic_algorithm import rcube_initial_population, cut_splice, random_displacement, CDO
from src.main_code.local_optimizers.bfgs import lbfgs_njit, BFGS
from src.main_code.local_optimizers.fire import FIRE
from data.data_handling import highscores
from src.main_code.classes import Potential
from collections.abc import Callable

TAG_RELAX = 1       #M -> W: (coords)               Relax a single cluster
TAG_MUTATE = 2      #M -> W: (parent1)              Mutate a single cluster and relax
TAG_CROSSOVER = 3   #M -> W: (parent1, parent2)     Crossover between 2 clusters and relax
TAG_RESULT = 4      #W -> M: (relaxed_coords)       The results of an operation by a worker
TAG_STOP = 5        #M -> W: None                   Termination signal

#==============================================================
#======================= Initializing =========================
#==============================================================


def parallel_genetic_algorithm(atom_count: int, 
                               potential: Potential,
                               pop_size: int | None = None, 
                               total_evaluations: int | None = None, 
                               max_runtime_s: int | None = None,
                               local_optimizer: Callable = lbfgs_njit,
                               p_crossover: float = 0.7,
                               cutoff_perc: float = 0.2,
                               max_frac: float = 0.2,
                               box_length: float | None = None,
                               seed: int | None = None,
                               log_info: bool = True,
                               ):
    '''
    A parallelized task-based implementation of the genetic algorithm. Generates a population of clusters,
    and through repeated mutation, crossover and local relaxation, attemtps to find the global minimum of a given potential energy surface.
    MPI is required to run, with at least 2 processes (1 master + >= 1 worker). 
    The master process (rank 0) handles the population and assigns tasks to the workers.
    The workers (rank > 0) perform the mutation or crossover, and the following local optimization, returning the results to the master process, which updates the population accordingly.

    :param int >= 2 atom_count: The number of atoms in the cluster to be optimized. It generates its own initial population of clusters.
    :param Potential potential: The potential energy functions for which optimization is to be performed.
    :param int >= 2 | None pop_size: The amount of clusters to be kept in the population at once. Testing showed smaller clusters perform better, with pop_size of O(10) outperforming larger populations when analyzing a 150 atom cluster. When None, defaults to a tested and reliable value, between 10 and 30 depending on the atom_count.
    :param int >= 1 | None total_evaluations: The total amount of eveluations (consisting of (either one mutation or one crossover) followed by relaxation). The main parameter to scale the optimizer with. Defaults to a tested value if None. If None and the maximum allowed time to run is not None, it will default to np.inf, effectively setting the program to run until the maximum allotted runtime is reached. Note: this parameter is NOT equal to the amount of generations, but effectively equal to #generations * #atoms.
    :param Callable local_optimizer: The local optimizer to locally relax the cluster. Should be FIRE, BFGS or bfgs_njit.
    :param float [0,1] p_crossover: The chance crossover is performed. If crossover is not performed, mutation is performed instead.
    :param float [0,1) cutoff_perc: Which part of the population is not eligible for crossover and mutation. I.e. cutoff_perc=0.2 => only the top 80% of clusters in the population can be selected.
    :param float > 0 max_frac: The maximum allowed distance which atoms are allowed to move in during mutation, as a fraction w.r.t. the distance to its neighbour.
    :param float > 0 | None box_length: The size of the box in which the atoms are initialized. If None, defaults to a box size such that the distance to the nearest neighbour of each atom is about 1.5.
    :param int | None seed: The seed used for the multiple random-number-generators used in the program. Due to asynchronous execution and the dynamic scheduling, this still does not guarantee identical results.
    :param bool log_info: Wether the highscores function is called automatically at the end of the optimizer. Only set to False if the result is manually tracked later on.
    
    :returns list[tuple[float, np.ndarray]]   population: A list containing the entire population at the end of all iterations. Each list item is a tuple with first the energy of a cluster, and second the coordinates of that cluster.

    :raises ValueError: When wrong parameters are entered 
    '''
    
    
    if not isinstance(atom_count, (int, np.integer)) or isinstance(atom_count, bool) or atom_count < 2:
        raise ValueError("atom_count must be an integer >= 2")

    if not isinstance(potential, Potential):
        raise TypeError("potential must be an instance of Potential")

    if pop_size is not None and (not isinstance(pop_size, (int, np.integer)) or isinstance(pop_size, bool) or pop_size < 2):
        raise ValueError("pop_size must be a positive integer >= 2 or None")

    if total_evaluations is not None and total_evaluations != np.inf and (
        not isinstance(total_evaluations, (int, np.integer)) or isinstance(total_evaluations, bool) or total_evaluations < 1
    ):
        raise ValueError("total_evaluations must be a positive integer, np.inf, or None")

    if max_runtime_s is not None and (isinstance(max_runtime_s, bool) or max_runtime_s <= 0):
        raise ValueError("max_runtime_s must be a positive number or None")

    if local_optimizer not in (FIRE, BFGS, lbfgs_njit):
        raise ValueError("local_optimizer must be one of FIRE, BFGS, or lbfgs_njit")

    if isinstance(p_crossover, bool) or not (0.0 <= p_crossover <= 1.0):
        raise ValueError("p_crossover must be in the interval [0, 1]")

    if isinstance(cutoff_perc, bool) or not (0.0 <= cutoff_perc < 1.0):
        raise ValueError("cutoff_perc must be in the interval [0, 1)")

    if isinstance(max_frac, bool) or max_frac <= 0:
        raise ValueError("max_frac must be strictly greater than 0")

    if box_length is not None and (isinstance(box_length, bool) or box_length <= 0):
        raise ValueError("box_length must be strictly greater than 0 or None")

    if seed is not None and (not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0):
        raise ValueError("seed must be a non-negative integer or None")

    if not isinstance(log_info, bool):
        raise TypeError("log_info must be a boolean")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    #One master process, all the others are workers.
    num_workers = comm.Get_size() - 1
    if num_workers < 1:
        raise ValueError("parallel_genetic_algorithm requires at least 2 MPI processes (1 master + >=1 worker)")

    try:
        if rank == 0:
            return _parallel_ga_master(comm=comm,
                                       num_workers=num_workers,
                                       atom_count=atom_count,
                                       potential=potential,
                                       pop_size=pop_size,
                                       total_evaluations=total_evaluations,
                                       max_runtime_s=max_runtime_s,
                                       p_crossover=p_crossover,
                                       cutoff_perc=cutoff_perc,
                                       box_length=box_length,
                                       seed=seed,
                                       log_info=log_info
                                       )
        else:
            _parallel_ga_worker(comm=comm, 
                                potential=potential,
                                local_optimizer=local_optimizer,
                                max_frac=max_frac,
                                seed=seed,
                                )
            return None
    except Exception as exc:
        print(f"[MPI Rank {rank}] Fatal error in parallel_genetic_algorithm: {exc}", flush=True)
        comm.Abort(1)




#==============================================================
#=================== RANK 0 MASTER PROCESS ====================
#==============================================================

def _parallel_ga_master(comm: MPI.Intracomm, 
                        num_workers: int,
                        atom_count: int, 
                        potential: Potential,
                        pop_size: int | None = None,
                        total_evaluations: int | None = None, 
                        max_runtime_s: int | None = None,
                        p_crossover: float = 0.7,
                        cutoff_perc: float = 0.2,
                        box_length: float | None = None,
                        seed: int | None = None,
                        log_info: bool = True,
                        ):

    rng = np.random.default_rng(seed)

    #The population count is defaulted to O(10) when pop_size == None.
    #Testing showed that small population counts work much better, also for large cluster sizes.
    if pop_size is None:
        pop_size = int(np.clip(atom_count * 0.25, 10, 30))
    elif pop_size < num_workers:
        pop_size = num_workers

    #If the user does not specify a total evaluation count, it is defaulted to a tested value.
    #If the user specifies a maximum runtime without specifying a evaulation count, it will iterate until the time limit.
    if total_evaluations is None and max_runtime_s is not None:
        total_evaluations = np.inf
    elif total_evaluations is None:    
        total_evaluations = int(pop_size * np.clip(10 * atom_count, 100, 10000))

    #Defining the function to check if the program is still within its allowed time limit.
    #If no limit is given, the function always returns True.
    if max_runtime_s is not None:
        t0 = t.time()
        def time_within_limit():
            return (t.time() - t0) < max_runtime_s
    else:
        def time_within_limit():
            return True

    #This sizing ensures that the distance from any atom to its neares neighbor is roughly 1.5
    #Ensuring the initial relaxing can be done quickly, and the atoms are within each others influence-range without being too close.
    if box_length is None:
        box_length = 3 * (atom_count ** (1 / 3))
    box_length = max(box_length, 3)

    #Initialize with distance to nearest neighbor approximately 1.5 for all cluster sizes, near minimum
    initial_population = rcube_initial_population(Np=pop_size, K=atom_count, r=box_length, rng=rng)
    population = []

    submitted_count = 0
    completed_count = 0
    active_workers = 0

    #Initial work dispatching to all workers
    for worker in range(1, num_workers + 1):
        #Population size has been set to at least equal worker size
        candidate = initial_population.pop()
        comm.send(candidate, dest=worker, tag=TAG_RELAX)
        submitted_count += 1
        active_workers += 1

    #Main asynchronous loop: if any worker is finished, update population and dispatch work
    while completed_count < total_evaluations:
        # if completed_count > 0 and completed_count % 10000 == 0 and population:
            # print(f"Evaluation status: {completed_count} / {total_evaluations}")
            # highscores(population[0][1], "gen_alg_parallelized", potential.potential_str, potential.potential_parameters, f"Pop_size={pop_size}, tot_evaluations={total_evaluations}, p_crossover={p_crossover}, N_workers={num_workers}")
        #Wait until any worker finishes its task
        status = MPI.Status()
        (relaxed_coords, energy) = comm.recv(
            source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status
        )
        worker_rank = status.Get_source()
        completed_count += 1
        active_workers -= 1

        population = _update_population(population=population, energy=energy, relaxed_coords=relaxed_coords, pop_size=pop_size)

        # Immediately dispatch the next task to this idle worker
        if submitted_count < total_evaluations:
            #Finish relaxing the randomly initialized population if applicable
            if len(initial_population) > 0:
                comm.send(initial_population.pop(), dest=worker_rank, tag=TAG_RELAX)
            #If the population ever becomes empty (it shouldn't), initialize a new cluster.
            elif len(population) == 0:
                fresh_cluster = rcube_initial_population(Np=1, K=atom_count, r=box_length, rng=rng)[0]
                comm.send(fresh_cluster, dest=worker_rank, tag=TAG_RELAX)
            #Boundary condition: pop_size=worker_size would lead to attempting to select 2 parents out of population of one.
            #Solution is implementing the >=2 condition
            elif rng.random() < p_crossover and len(population) >= 2:
                # Rank 0 ONLY picks parents; worker handles cut_splice and relax or mutate and relax
                parent1, parent2 = _select_parents(population, cutoff_perc=cutoff_perc, rng=rng)
                comm.send((parent1, parent2), dest=worker_rank, tag=TAG_CROSSOVER)
            else:
                #A chance of (1 - p_crossover) that mutation happens
                parent1 = _select_single(population, cutoff_perc=cutoff_perc, rng=rng)
                comm.send(parent1, dest=worker_rank, tag=TAG_MUTATE)

            submitted_count += 1
            active_workers += 1

    #Wait for exit of all workers, collect their data and stop sending new tasks. 
    while active_workers > 0:
        status = MPI.Status()
        (relaxed_coords, energy) = comm.recv(
            source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status
        )
        population = _update_population(population, energy, relaxed_coords, pop_size=pop_size)
        active_workers -= 1

    #Terminate the worker processes
    for worker_rank in range(1, num_workers + 1):
        comm.send(None, dest=worker_rank, tag=TAG_STOP)

    if log_info:
        #Update database with (hopefully) a new highscore!
        highscores(population[0][1], "gen_alg_parallelized", potential.potential_str, potential.potential_parameters, 
                f"Pop_size={pop_size}, tot_evaluations={total_evaluations}, p_crossover={p_crossover}, N_workers={num_workers}")

    return population



#==============================================================
#=================== RANK >0 WORKER PROCESS ===================
#==============================================================


def _parallel_ga_worker(comm: MPI.Intracomm, 
                        potential: Potential, 
                        local_optimizer: Callable,
                        max_frac: float = 0.2,
                        seed: int | None = None):

    worker_seed = None if seed is None else seed + comm.Get_rank()
    rng = np.random.default_rng(worker_seed)

    if local_optimizer == FIRE:
        def local_optimizer_wrapper(coords):
            return local_optimizer(coords, 
                                   potential.potential_derivative,
                                   Nmax=25000)
    elif local_optimizer == BFGS:
        def local_optimizer_wrapper(coords):
            return local_optimizer(coords, 
                                   potential.potential_derivative, 
                                   potential.potential_func,
                                   max_iter=2500)
    elif local_optimizer == lbfgs_njit:
        def local_optimizer_wrapper(coords):
            return local_optimizer(coords, 
                                   potential.potential_derivative_njit, 
                                   potential.potential_func_njit,
                                   max_iter=2500)[0]
    else:
        raise ValueError("Unknown local optimizer entered.")

    #Since JIT-compilation takes about 3 seconds (profiling results), 
    # warmup is not really required, so the compilation will happen as soon as lbfgs is encounterd the first time.


    while True:
        status = MPI.Status()
        message = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
        tag = status.Get_tag()

        #IF any message is send with TAG_STOP, abort the loop (and reaching the end of the function will terminate the worker program)
        if tag == TAG_STOP:
            break

        #Only relaxation: passing the input coordinates on
        if tag == TAG_RELAX:
            candidate = message

        #Mutation: altering the input coordinates before also relaxing them
        elif tag == TAG_MUTATE:
            candidate = _mutate(message, max_frac=max_frac, rng=rng)

        #Crossover: Perform crossover between the two parents sent, and relax the child
        elif tag == TAG_CROSSOVER:
            #Also passing the max_frac, since crossover falls back on mutation when it can not find a valid cut.
            candidate = _crossover(message[0], message[1], max_frac=max_frac, rng=rng)

        relaxed_coords = local_optimizer_wrapper(candidate)
        final_energy = potential.potential(relaxed_coords)

        comm.send((relaxed_coords, final_energy), dest=0, tag=TAG_RESULT)


#==============================================================
#=============== Population management (Rank 0) ===============
#==============================================================
def _update_population(population: list[tuple[float, np.ndarray]], 
                       energy: float, 
                       relaxed_coords: np.ndarray,
                       pop_size: int,
                       energy_tol: float = 1e-5,
                       inertia_tol: float = 1e-3) -> list[tuple[float, np.ndarray]]:
    
    #If the new cluster has approximately the same energy as an existing cluster,
    #it is checked if it also has the same moment of inertia. If so, it is a duplicate and can be discarded
    new_inertia = None
    for existing_energy, existing_coords in population:
        if abs(energy - existing_energy) < energy_tol:
            #Only check for moment of inertia if energy is similar (to save on runtime)
            if new_inertia is None:
                new_inertia = _principal_moments_of_inertia(relaxed_coords)

            existing_inertia = _principal_moments_of_inertia(existing_coords)
            if np.allclose(new_inertia, existing_inertia, rtol=inertia_tol, atol=1e-8):
                return population

    #If the population is still filling up from initial relaxation , insert & sort
    if len(population) < pop_size:
        population.append((energy, relaxed_coords))
        population.sort(key=lambda item: item[0])
        return population

    #If the pool is full: replace the worst individual if new one better
    #(Automatically preserves the top pop_size unique minima / elitism)
    worst_energy, _ = population[-1]
    if energy < worst_energy:
        population[-1] = (energy, relaxed_coords)
        population.sort(key=lambda item: item[0])

    return population

def _principal_moments_of_inertia(coords: np.ndarray) -> np.ndarray:
    # Center on center of mass, build 3x3 inertia tensor I, return sorted eigenvalues
    centered = coords - np.mean(coords, axis=0)
    r_sq = np.sum(centered ** 2, axis=1)
    I = np.eye(3) * np.sum(r_sq) - (centered.T @ centered)
    return np.linalg.eigvalsh(I)  # Already sorted ascending by eigvalsh

#==============================================================
#================ Selection functions (RANK 0) ================
#==============================================================

def _select_parents(population: list[tuple[float, np.ndarray]],
                    cutoff_perc: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    survivor_count = max(2, int(len(population) * (1.0 - cutoff_perc)))
    i, j = rng.choice(survivor_count, size=2, replace=False)
    return population[i][1], population[j][1]


def _select_single(population: list[tuple[float, np.ndarray]],
                   cutoff_perc: float,
                   rng: np.random.Generator) -> np.ndarray:
    survivor_count = max(1, int(len(population) * (1.0 - cutoff_perc)))
    i = int(rng.integers(0, survivor_count))
    return population[i][1]

#==============================================================
#==== Worker operators (reusing sequential implementation) ====
#==============================================================

def _mutate(coords, max_frac: float, rng: np.random.Generator) -> np.ndarray:
    #This is called after the chance for mutation was already rolled, so probability here is one.
    rand_float = rng.random()
    if rand_float < 0.25:
        return random_displacement(coords, prob=1, max_frac=max_frac, rng=rng)
    elif rand_float < 0.5:
        return _hemisphere_twist_mutation(coords, rng)
    elif rand_float < 0.75:
        return _surface_hop_mutation(coords, rng)
    else:
        return CDO(coords, prob=1, max_frac=0.2, rng=rng)
    
def _crossover(parent1, parent2, rng: np.random.Generator, max_frac) -> np.ndarray:
    #If no possible cut is found in 1000 tries, catch the Runtime error cut_splice throws
    rand_float = rng.random()
    if rand_float < 0.5:
        try:
            coords = cut_splice((parent1, parent2), 1000, rng=rng)
            return coords
        except RuntimeError:
            return _mutate(parent1, max_frac=max_frac, rng=rng)
    else: 
        return _core_shell_crossover(parent1, parent2, rng)

#==============================================================
#================ Additional worker functions =================
#==============================================================



def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """
    Generates a uniformly distributed 3D rotation matrix in SO(3) using QR decomposition.
    """
    # Decompose a random 3x3 Gaussian matrix into an orthogonal matrix Q and upper-triangular R
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    
    # Enforce positive diagonal entries on R so Q is distributed uniformly (Haar measure)
    q *= np.sign(np.diag(r))
    
    # Flip a column if determinant is -1 to ensure a pure rotation (det = +1) without reflection
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
        
    return q


def _core_shell_crossover(parent1: np.ndarray, parent2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Creates an offspring cluster by combining the inner core of parent1 with the outer shell of parent2.
    Preserves compact central motifs while exploring different surface arrangements.
    """
    n_atoms = len(parent1)
    
    # Center both parent clusters at the origin and apply independent random 3D rotations
    c1 = (parent1 - np.mean(parent1, axis=0)) @ _random_rotation_matrix(rng)
    c2 = (parent2 - np.mean(parent2, axis=0)) @ _random_rotation_matrix(rng)

    # Randomly choose the core size k between 25% and 75% of the total atom count
    k = int(rng.integers(max(1, n_atoms // 4), max(2, (3 * n_atoms) // 4)))
    
    # Select the k atoms closest to the center of mass from parent1
    idx1 = np.argsort(np.linalg.norm(c1, axis=1))[:k]
    
    # Select the remaining (n_atoms - k) outermost atoms from parent2
    idx2 = np.argsort(np.linalg.norm(c2, axis=1))[k:]
    
    # Merge the selected core and outer shell coordinates into a single N-atom child cluster
    return np.vstack((c1[idx1], c2[idx2]))


def _surface_hop_mutation(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Mutates a cluster by relocating its outermost atom to a new random position on the outer shell.
    Helps resolve incomplete surface layers without disrupting the relaxed inner core.
    """
    # Shift the cluster so its center of mass sits at the origin
    c = coords - np.mean(coords, axis=0)
    
    # Compute each atom's radial distance from the center of mass
    radii = np.linalg.norm(c, axis=1)
    
    # Identify the index of the atom farthest from the center of mass
    outer_idx = int(np.argmax(radii))
    
    # Sample a random 3D direction vector and normalize it to unit length
    new_dir = rng.normal(size=3)
    new_dir /= np.linalg.norm(new_dir)
    
    # Place the selected outer atom along the new direction at a slightly jittered shell radius
    c[outer_idx] = new_dir * (radii[outer_idx] * rng.uniform(0.9, 1.1))
    
    return c


def _hemisphere_twist_mutation(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Mutates a cluster by slicing it along a random plane through the origin and rotating one half.
    Allows multi-shell clusters to escape symmetry traps and snap into lower-energy registries.
    """
    # Center the cluster on its center of mass
    c = coords - np.mean(coords, axis=0)
    
    # Choose a random unit normal vector to define both the cutting plane and rotation axis
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    
    # Identify all atoms lying on the positive side of the cutting plane
    mask = (c @ axis) > 0
    
    # Draw a random twist angle between 15 and 60 degrees in either clockwise or counter-clockwise direction
    theta = rng.uniform(np.pi / 12, np.pi / 3) * rng.choice([-1.0, 1.0])
    
    # Precompute the cross-product term needed for Rodrigues' rotation formula
    k_cross = np.cross(axis, c[mask])
    
    # Rotate the selected hemisphere of atoms around `axis` by angle `theta`
    c[mask] = (c[mask] * np.cos(theta)
               + k_cross * np.sin(theta)
               + axis * ((c[mask] @ axis)[:, None] * (1.0 - np.cos(theta))))
    
    return c



#========================================================================================================================
#========================================================================================================================
#Warning: The program requires parallelism using mpi and can not be started w/o using the following line in the terminal:
#             mpiexec -n 8 "C:\Program Files\Python313\python.exe" -m src.main_code.global_optimizers.ga_parallel
#==================== Replace Python interpreter if required. replace 8 by your device's core count. ====================
#========================================================================================================================
#========================================================================================================================

def evaluate_minimum(trials, initial_known_min=None, tol=1e-6):
    known_min = initial_known_min
    min_achieved_count = 0
    found_new_min = False

    for score in trials:
        if known_min is None or score < known_min - tol:
            known_min = score
            min_achieved_count = 1
            if initial_known_min is not None:
                found_new_min = True
        elif abs(score - known_min) <= tol:
            min_achieved_count += 1

    if known_min is None:
        # print(
        #     "No minimum available (trials empty and no initial_known_min).",
        #     flush=True,
        # )
        return None

    label = "New minimum" if found_new_min else "Known minimum"
    # print(
    #     f"{label} ({known_min:.6f}) was achieved {min_achieved_count} "
    #     "time(s) during this run.",
    #     flush=True,
    # )
    return known_min


def run_OP_trials(start_n, end_n, restarts=20):
    from src.main_code.classes import OscillatingPair
    from data.data_handling import read_database
    from src.main_code.potentials_calculations import cluster_potential, make_tapered_oscillating_pair_potential

    potential = OscillatingPair()
    tapered_oscillating_pair_potential = make_tapered_oscillating_pair_potential(frequency=7.5, phase_shift=0.59)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    if rank == 0:
        out_dir = os.environ.get("OUT_DIR", ".")
        os.makedirs(out_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(out_dir, f"Summary_OP_N{start_n}_{end_n}_{timestamp}.txt")
        
        with open(output_file, "w") as f:
            f.write("======================================================================\n")
            f.write(f"FINAL SUMMARY ACROSS CLUSTER SIZES N={start_n}-{end_n}\n")
            f.write("======================================================================\n")

    
    summary_records = []

    for i in range(start_n, end_n + 1):
        best_overall = None
        run_scores = []

        if rank == 0:
            best_coords_initial = read_database(i, 'OP', (7.5, 0.59))
            initial_known_min = (
                            cluster_potential(best_coords_initial, potential_func=tapered_oscillating_pair_potential)
                            if best_coords_initial is not None
                            else None
            )

        for j in range(restarts):
            if j % 2 == 0:
                # WIDE + DEEP (10 runs): full 5*N structural diversity + 14*N generations
                pop_size = int(np.clip(5.0 * i, 128, 750))
                gens = int(np.clip(14 * i, 350, 2100))
                mode = "WIDE"
            else:
                # ULTRA-DEEP (10 runs): focused 2*N pool + 26*N generations to escape deceptive traps
                pop_size = int(np.clip(2.0 * i, 64, 300))
                gens = int(np.clip(26 * i, 700, 3900))
                mode = "DEEP"

            total_evals = int(pop_size * gens)

            # if rank == 0:
                # print(
                #     f"[GA] N={i} | Run {j + 1}/{restarts} [{mode}] "
                #     f"(pop={pop_size}, evals={total_evals}",
                #     flush=True,
                # )

            pop = parallel_genetic_algorithm(
                i,
                potential,
                pop_size=pop_size,
                total_evaluations=total_evals
            )

            if rank == 0 and pop:
                run_best = float(pop[0][0])
                run_scores.append(run_best)
                best_overall = run_best if best_overall is None else min(best_overall, run_best)
                # print(
                #     f"[GA] N={i} | Run {j + 1}/{restarts} Done | "
                #     f"Run best={run_best:.6f} | Overall N={i} best={best_overall:.6f}",
                #     flush=True,
                # )

        if rank == 0:
            # print(f"--- Summary for N={i} ({restarts} runs) ---", flush=True)
            best_overall = evaluate_minimum(run_scores, initial_known_min=initial_known_min)

            tol = 1e-6
            if initial_known_min is None or (best_overall is not None and best_overall < initial_known_min - tol):
                status = "NEW MINIMUM"
            else:
                status = "Known minimum"

            hits = sum(1 for s in run_scores if best_overall is not None and abs(s - best_overall) <= tol)
            summary_records.append((i, status, best_overall, hits, restarts))

            min_str = f"{best_overall:.6f}" if best_overall is not None else "N/A"
            line = f"N={i:3d} | {status:<13} | E = {min_str:>13} | Hits: {hits:2d}/{restarts}"

            # Append immediately to disk so completed N values survive wall-time limits
            with open(output_file, "a") as f:
                f.write(line + "\n")
                f.flush()


if __name__ == "__main__":
    N_min = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    N_max = int(sys.argv[2]) if len(sys.argv) > 2 else 35
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    run_OP_trials(N_min, N_max, n)