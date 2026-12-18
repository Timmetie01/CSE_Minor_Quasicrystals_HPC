from src.main_code.local_optimizers.fire import FIRE
from src.main_code.potentials_calculations import make_lennard_jones_potential, cluster_potential, make_lennard_jones_derivative
import numpy as np
from tqdm import tqdm
import time
# based on thesis with name Analyzing The Impact of Mutations on
# Genetic Algorithms for Finding the Lowest
# Energy Structure of Atomic Clusters


def GA(initial_population, selection, crossover, mutation, local_optimizer,
       number_of_iterations=100, elitism=5, max_runtime_s=None, history=None, verbose=False, potential_func=None, bench_rec=None):
    """
    Performs global geometry optimization of a particle cluster using a modifiable genetic algorithm.
    
    :param initial_population: list of np-arrays
        List of clusters to start the optimization from
    :param selection: callable
        Function to select parent pairs from the population
    :param crossover: callable
        Function to perform crossover between parent pairs
    :param mutation: callable
        Function to perform mutation on offspring
    :param local_optimizer: callable
        Function to optimize the geometry of a single cluster
    :param number_of_iterations: int | None, optional
        Number of iterations for the genetic algorithm (default is 100)
    :param elitism: int >= 0
        number of best clusters to be directly copied into next generation
    :param float max_runtime_s:
        The maximum amount of seconds the program will run, it cleanly ends afterwards. If iteration count is None, will run until max_runtime is reached.
    :param history: lst containing one int > 0 or None
        if None normal output, if passed a lst containing int > 0 every intvalue generations the lst gets appended with a tuple (generation number, generation of clusters)
        . History is passed by reference
    :param verbose: boolean
        by default False if True adds loading bar showing completion percentge total time and time per iteration 
    :param Callable potential_func:
        The potential function used in cluster_potential. Only required when bench_rec is not none.     
    :param BenchmarkRun bench_rec:
        Benchmark class that, if not None, is called to track the minimum energy over runtime.  
    :returns: list of np-arrays if record_every = 0 (default)
        List of optimized clusters after the specified number of iterations
    :returns: list of tuples of (gen and list of np-arrays) if recocord every > 0:
        List history of populations and generation number to be used for furhter analysis
    :raises ValueError: invalid argument
                if parameters are not of specified type and bound 
    :raises ValueError: invalid argument
                if elitism is greater than or equal to the population size
    """ 
    if history == None:
        history = [0]
    elif not isinstance(history,list) or len(history) != 1:
        raise ValueError("history must be a list of len 1")    

    t0 = time.time()
    def within_runtime():
        if max_runtime_s is not None:
            return (time.time() - t0) < max_runtime_s
        elif number_of_iterations is None:
            raise ValueError("Can not decide runtime when both iteration count and max_runtime_s are none.")
        else:
            return True
    
    #unpack history 
    if len(history):
        record_every = history[0]
        history.pop(0)
    
    if not isinstance(initial_population, list) or len(initial_population) < 2:
        raise ValueError("initial_population must be a list of at least two clusters")
    if not all(callable(f) for f in (selection, crossover, mutation, local_optimizer)):
        raise ValueError("selection, crossover, mutation and local_optimizer must be callable")
    if not isinstance(number_of_iterations, int) or number_of_iterations < 0:
        raise ValueError("number_of_iterations must be a non-negative integer")
    if not isinstance(elitism, int) or elitism < 0:
        raise ValueError("elitism must be a non-negative integer")
    if not isinstance(record_every, int) or record_every < 0:
        raise ValueError("record_every must be a non-negative integer")
    if not isinstance(verbose, bool):
        raise ValueError("verbose must be a boolean")

    Np = len(initial_population)

    if elitism >= Np:
        raise ValueError("elitism is greater than or equal to the population size")
    
    No = Np - elitism  # number of population to be operated on outside of elitism
    selection = make_callables(selection, N=No, elitism=elitism)

    # Relax the starting population once (element-by-element)
    # Ready to swap for parallel map later, e.g.: pool.map(local_optimizer, initial_population)
    current_population = [local_optimizer(c) for c in initial_population]



    for gen in tqdm(range(number_of_iterations), desc="GA", disable=not verbose):
        parent_pairs, elitism_lst = selection(current_population)
        children = [crossover(pair) for pair in parent_pairs]
        children = [mutation(c) for c in children]
        current_population = [local_optimizer(c) for c in children]  # Relax each child
        current_population.extend(elitism_lst)  # Add elitist clusters if elitism > 0


        if record_every and (gen % record_every == 0 or gen == number_of_iterations - 1):
            history.append((gen + 1, [c.copy() for c in current_population]))
        if bench_rec is not None and gen % 10 == 0:
            bench_rec.track_record(gen, cluster_potential(elitism_lst[0], potential_func), elitism_lst[0])

        if not within_runtime(): break

    
    return current_population
   
def truncation_selection(population,potential_func, cutoff_perc,N, elitism=0,rng = None):
    '''
        Perfoms truncation selection on a population of clusters based on their potential energies.
    
        :param population: list of np-arrays
            List of clusters to select from
        :param potential_func: callable
            Function to calculate the potential energy of a cluster
        :param cutof_perc: float between in [0,1)
            Percentage of the population to remove
        :param N: positive integer > 0
            Number of parent pairs to create
        :param elitism: positive int >0
            number of best individuals to directly added to next generation, error handling inside GA
        :returns: List of np-arrays,
            List of parent pairs
        :raises ValueError: invalid argument
            if parameters are not of specified type and bound 
        :raises ValueError: Cutoff percentage is too low,
        atleast 2 survivors must remain after truncation          
        '''   
    if not isinstance(population, list) or not all(isinstance(cluster, np.ndarray) for cluster in population):  # maybe remove once optemizing 
        raise ValueError("population must be a list of np-arrays")
    if not callable(potential_func):
        raise ValueError("potential_func must be a callable")
    if not isinstance(cutoff_perc, (int, float)) or not 0 <= cutoff_perc < 1:
        raise ValueError("cutof_perc must be a float between 0 and 1")
    if not isinstance(N, int) or N <= 0:
        raise ValueError("N must be a positive integer")
    if rng is None:
        rng = np.random.default_rng()
    # initialisation and sorting population
    parent_pair_pool = []
    elitism_lst = []
    Np = len(population)
    fitness_list = [
        (cluster_potential(cluster, potential_func), cluster)
        for cluster in population
    ]
    # Sort ascending: most negative (best) -> most positive (worst)
    fitness_list.sort(key=lambda x: x[0])

    # Extract top `elitism` clusters (copied so in-place mutations don't alter elites)
    elitism_lst = [
        cluster.copy() for energy, cluster in fitness_list[:elitism]
    ]
    # Truncate population leaving only the best individuals
    cutoff_amount = int(Np * cutoff_perc)
    survivor_amount = Np - cutoff_amount

    if survivor_amount < 2:
        raise ValueError("At least two individuals must remain after truncation")

    truncated_list = [
        cluster for energy, cluster in fitness_list[:survivor_amount]
    ]
    # Randomly select parent pairs from the truncated list without replacement using indices
    for _ in range(N):
        i, j = rng.choice(survivor_amount, size=2, replace=False)
        parent_pair_pool.append((truncated_list[i], truncated_list[j]))

    return parent_pair_pool , elitism_lst

def rcube_initial_population(Np, K, r, rng = None):
    '''
    random initilization of a population with N clusters all containing K atoms bounded inside a cube around the origin with side length r

    :param N: positive integer > 0 
         population size
    :param K: positive integer > 0
        cluster size
    :param r: positive float or integer > 0
        side length of bounding cube
    :param rng: np.random.Generator or None
        random number generator (for reproducibility)
    :returns: List of np-arrays,
        containing the randomly initialised clusters    
    :raises ValueError: invalid argument
        if parameters are not of specified type and bound           
    '''  
    if not isinstance(Np,int) or Np <= 0:
        raise ValueError("N must be a integer value greater then 0")
    if not isinstance(K,int) or K <= 0:
            raise ValueError("K must be a integer value greater then 0")
    if not isinstance(r,(int,float)) or r <= 0:
        raise ValueError("r must be a float value greater then 0")
    if rng is None:
        rng = np.random.default_rng()
    population = [rng.uniform(-r/2, r/2, size=(K, 3)) for _ in range(Np)]
    return population

def cut_splice(parent_pair, max_attempts=1000, rng=None, return_details= False ):
    '''
    Cut and splice crossover operator for two clusters of the same size.
    Both clusters are centered on their centers of mass, then cut by a random
    plane through the origin. Atoms on the positive side of the plane from
    parent 1 are combined with atoms on the negative side from parent 2.
    Planes are redrawn until the child has the same number of atoms as the parents.

    :param parent_pair: tuple or list of two np-arrays of shape (M, 3)
        the parent clusters to crossover
    :param max_attempts: int
        maximum number of random planes to try
    :param rng: np.random.Generator or None
        random number generator (for reproducibility)
    :param return_details: boolean default is False
        if True the function instead returns a dictionary containing the parent_pair, unit normal that made the succesfull cut, masks of the succesfull cuts and the child    
    :returns: np-array of shape (M, 3)
        by defualt returns the offspring cluster (centered on its center of mass)
    :returns: dictionary if return_details = True
            the function instead returns a dictionary containing the parent_pair, unit normal that made the succesfull cut, masks of the succesfull cuts and the child
    :raises ValueError: if the parent clusters have different sizes or
        parameters are not of the specified type and bound
    :raises RuntimeError: if no valid cut is found within max_attempts
    '''
    if (not isinstance(parent_pair, (list, tuple)) or len(parent_pair) != 2
            or not all(isinstance(c, np.ndarray) for c in parent_pair)):
        raise ValueError("parent_pair must be a list or tuple of two numpy array clusters")
    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")

    parent1, parent2 = parent_pair
    M = len(parent1)
    if len(parent2) != M:
        raise ValueError("Parent clusters must have the same number of atoms")
    if parent1.ndim != 2 or parent1.shape[1] != 3 or parent2.shape != parent1.shape:
        raise ValueError("Each parent must have shape (M, 3)")


    if rng is None:
        rng = np.random.default_rng()


    # centering the clusters on their centers of mass
    parent1 = parent1 - parent1.mean(axis=0)
    parent2 = parent2 - parent2.mean(axis=0)

    for _ in range(max_attempts):
        # random plane through the origin: uniform random unit normal vector
        normal = rng.normal(size=3)
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm

        keep1 = parent1 @ normal >= 0   # atoms of parent 1 on the positive side
        keep2 = parent2 @ normal < 0    # atoms of parent 2 on the negative side

        # only accept if the child has the same number of atoms as the parents
        if keep1.sum() + keep2.sum() == M:
            child = np.vstack((parent1[keep1], parent2[keep2]))
            if return_details:
                return {
                    "p1": parent1,
                    "p2": parent2,
                    "normal": normal,
                    "keep1": keep1,
                    "keep2": keep2,
                    "child": child,
                }
            return child - child.mean(axis=0)  # re-center the offspring

    raise RuntimeError(f"No valid cut found in {max_attempts} attempts")

def random_displacement(cluster, prob=0.25, max_frac=0.1, rng = None):
    '''
    Mutation operator: with probability `prob`, displace every atom by a random
    vector whose length is at most `max_frac` times the average pairwise
    distance of the cluster.

    :param cluster: np-array of shape (M, 3)
    :param prob: float in [0, 1]
        probability that the mutation is applied at all
    :param max_frac: float > 0
        maximum displacement as a fraction of the average pairwise distance
    :param rng: np.random.Generator or None
        random number generator to use
    :returns: np-array of shape (M, 3)
        a new cluster (the input is never modified)
    '''
    if not isinstance(cluster, np.ndarray) or cluster.ndim != 2 or cluster.shape[1] != 3:
        raise ValueError("cluster must be a numpy array of shape (M, 3)")
    if not 0 <= prob <= 1:
        raise ValueError("prob must be between 0 and 1")
    if max_frac <= 0:
        raise ValueError("max_frac must be positive")

    if rng is None:
        rng = np.random.default_rng()
    #only mutate cluster with probability prob.
    if rng.random() >= prob:
        return cluster.copy()  

    # no pairwise distances to define a scale
    M = len(cluster)
    if M < 2:
        return cluster.copy()  

    # average pairwise distance over all unique pairs similair to potential energy calculation 
    diffs = cluster[:, None, :] - cluster[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    avg_dist = dists[np.triu_indices(M, k=1)].mean()
    max_disp = max_frac * avg_dist

    # uniform random direction on the 3d sphere and random length in [0, max_disp]

    # each row of directions is a random vector in 3D where each component is drawn from a standard normal distribution after which it is normalized.
    directions = rng.normal(size=(M, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    #uniform random lengths in [0, max_disp] for each atom
    lengths = max_disp * rng.random(size=(M, 1))

    return cluster + directions * lengths 

# non biased muatation magnitude in cluster size based on  https://doi.org/10.1021/ci400224z
def CDO(cluster, prob=0.25, max_frac=0.1, rng=None):
    '''
    Mutation operator: with probability `prob`, displace every atom along each
    Cartesian axis (x, y, z) by an independent uniform random value in
    [-max_disp, +max_disp], where `max_disp` is `max_frac` times the median
    nearest-neighbor distance of the cluster.

    :param cluster: np-array of shape (M, 3)
    :param prob: float in [0, 1]
        probability that the mutation is applied at all
    :param max_frac: float > 0
        maximum displacement along each Cartesian axis as a fraction of the
        median nearest-neighbor distance
    :param rng: np.random.Generator or None
        random number generator to use
    :returns: np-array of shape (M, 3)
        a new cluster (the input is never modified)
    '''
    if not isinstance(cluster, np.ndarray) or cluster.ndim != 2 or cluster.shape[1] != 3:
        raise ValueError("cluster must be a numpy array of shape (M, 3)")
    if not 0 <= prob <= 1:
        raise ValueError("prob must be between 0 and 1")
    if max_frac <= 0:
        raise ValueError("max_frac must be positive")

    if rng is None:
        rng = np.random.default_rng()
    # only mutate cluster with probability prob
    if rng.random() >= prob:
        return cluster.copy()

    # no pairwise distances to define a scale when M < 2
    M = len(cluster)
    if M < 2:
        return cluster.copy()

    # pairwise Euclidean distances d_ij = ||r_i - r_j||
    diffs = cluster[:, None, :] - cluster[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    # ignore self-distances on the diagonal
    np.fill_diagonal(dists, np.inf)
    # nearest-neighbor distance per atom;
    bond_scale = np.median(np.min(dists, axis=1))

    max_disp = max_frac * bond_scale

    # uniform random displacement inside a cube [-max_disp, +max_disp]^3 centered on each atom
    displacements = rng.uniform(-max_disp, max_disp, size=(M, 3))

    return cluster + displacements

def make_callables(operator, **kwargs):
    '''
    Binds keyword arguments to operator and local optimizer, returns a callable.
    The convention here is that the first argument of a operators procedure 
    is for the clusters (pairs).

    :param operator: callable
        operators function
    :param kwargs: keyword arguments
        arguments of the operators procedure besides the first
    :returns: callable
    '''
    def operator_wrapper(clusters, **extra_kwargs):
        return operator(clusters, **{**kwargs, **extra_kwargs})
    return operator_wrapper    