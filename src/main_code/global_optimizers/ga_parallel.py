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




import numpy as np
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
                               local_optimizer: Callable = lbfgs_njit,
                               p_crossover: float = 0.7,
                               cutoff_perc: float = 0.2,
                               max_frac: float = 0.2,
                               elitism: float = 0.1,
                               box_length: float | None = None,
                               seed: int | None = None,
                               log_info: bool = True,
                               ):
    if atom_count < 2:
        raise ValueError("atom_count must be at least 2")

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
                                       p_crossover=p_crossover,
                                       cutoff_perc=cutoff_perc,
                                       elitism=elitism,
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
                        p_crossover: float = 0.7,
                        cutoff_perc: float = 0.2,
                        elitism: float = 0.1,
                        box_length: float | None = None,
                        seed: int | None = None,
                        log_info: bool = True,
                        ):

    rng = np.random.default_rng(seed)

    if pop_size is None:
        pop_size = int(np.clip(max(4 * num_workers, 5 * atom_count), 128, 1000))
    elif pop_size < num_workers:
        pop_size = num_workers
    
    if total_evaluations is None:
        total_evaluations = int(pop_size * np.clip(4 * atom_count, 150, 500))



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

        #Wait until any worker finishes its task
        status = MPI.Status()
        (relaxed_coords, energy) = comm.recv(
            source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status
        )
        worker_rank = status.Get_source()
        completed_count += 1
        active_workers -= 1

        population = _update_population(
            population=population,
            energy=energy,
            relaxed_coords=relaxed_coords,
            pop_size=pop_size,
            elitism=elitism,
            rng=rng,
        )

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

    #Wait for exit of all workers, collect their data and stop sending new tasks
    while active_workers > 0:
        status = MPI.Status()
        (relaxed_coords, energy) = comm.recv(
            source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status
        )
        population = _update_population(
            population=population,
            energy=energy,
            relaxed_coords=relaxed_coords,
            pop_size=pop_size,
            elitism=elitism,
            rng=rng,
        )
        active_workers -= 1

    #Terminate the worker processes
    for worker_rank in range(1, num_workers + 1):
        comm.send(None, dest=worker_rank, tag=TAG_STOP)

    if log_info:
        #Update database with hopefully a new highscore!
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
                       elitism: float = 0.1,
                       rng: np.random.Generator | None = None,
                       energy_tol: float = 1e-5,
                       inertia_tol: float = 1e-3) -> list[tuple[float, np.ndarray]]:
    
    # 1. Duplicate filter: discard if energy AND principal moments of inertia match an existing member
    new_inertia = None
    for existing_energy, existing_coords in population:
        if abs(energy - existing_energy) < energy_tol:
            if new_inertia is None:
                new_inertia = _principal_moments_of_inertia(relaxed_coords)

            existing_inertia = _principal_moments_of_inertia(existing_coords)
            if np.allclose(new_inertia, existing_inertia, rtol=inertia_tol, atol=1e-8):
                return population

    # 2. Initial population fill-up
    if len(population) < pop_size:
        population.append((energy, relaxed_coords))
        population.sort(key=lambda item: item[0])
        return population

    # 3. Full pool replacement with protected elite slice [0 : n_elite]
    n_elite = max(1, min(pop_size, int(elitism * pop_size)))

    # If the new cluster beats the worst elite, insert it and evict the overall worst member
    if energy < population[n_elite - 1][0]:
        population[-1] = (energy, relaxed_coords)
        population.sort(key=lambda item: item[0])
        return population

    # Otherwise, replace a random member in the non-elite exploration tail [n_elite : pop_size]
    if n_elite < pop_size:
        if rng is None:
            rng = np.random.default_rng()
        replace_idx = int(rng.integers(n_elite, pop_size))
        population[replace_idx] = (energy, relaxed_coords)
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
    return CDO(coords, prob=1, max_frac=max_frac, rng=rng)
    
def _crossover(parent1, parent2, rng: np.random.Generator, max_frac) -> np.ndarray:
    #If no possible cut is found in 1000 tries, catch the Runtime error cut_splice throws
    try:
        coords = cut_splice((parent1, parent2), 1000, rng=rng)
        return coords
    except RuntimeError:
        return _mutate(parent1, max_frac=max_frac, rng=rng)




#========================================================================================================================
#========================================================================================================================
#Warning: The program requires parallelism using mpi and can not be started w/o using the following line in the terminal:
#             mpiexec -n 8 "C:\Program Files\Python313\python.exe" -m src.main_code.global_optimizers.ga_parallel
#==================== Replace Python interpreter if required. replace 8 by your device's core count. ====================
#========================================================================================================================
#========================================================================================================================


if __name__ == "__main__":
    from src.main_code.classes import OscillatingPair

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    op = OscillatingPair()

    for i in range(100, 101):
        if rank == 0:
            print(f"[GA] Starting N_atoms={i} (range 2-101)", flush=True)
        pop = parallel_genetic_algorithm(i, op,log_info=False,pop_size=25,total_evaluations=40)
        if rank == 0 and pop:
            print(f"[GA] Finished N_atoms={i} | Best energy={pop[0][0]:.6f}", flush=True)