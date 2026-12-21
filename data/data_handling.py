import numpy as np
from datetime import datetime
from pathlib import Path
from src.main_code.potentials_calculations import cluster_potential, make_lennard_jones_potential, make_oscillating_pair_potential, make_tapered_oscillating_pair_potential
import re, os, signal
from filelock import FileLock

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
WALES_DIR = DATA_DIR / "LJ_data_wales"
RECORDS_DIR = DATA_DIR / "records"
RECORDS_LOCK = RECORDS_DIR / ".records.lock"

#The following constants define which methods and potentials are allowed in the folder structure.
#These sets are imported throughout the project and tests, so only change when really necessary.
ALLOWED_POTENTIALS = {"LJ", "OP", "raw_OP"}
# Previous records remain available for comparisons, but new writes use LBH.
LEGACY_BH_METHODS = {"basin_hopping", "basin_hopping_xgb", "basin_hopping_ml"}
LBH_METHODS = {
    ("LJ", False): "lbh_lj_sequential",
    ("LJ", True): "lbh_lj_parallel",
    ("OP", False): "lbh_op_sequential",
    ("OP", True): "lbh_op_parallel",
}
ALLOWED_METHODS = {
    *LBH_METHODS.values(),
    "genetic_algorithm",
    "gen_alg_parallelized",
    "parallel_tempering",
    "parallel_tempering_numba",
    "simulated_annealing",
    "pure_lbfgs",
}


def lbh_method(potential_str: str, parallel: bool) -> str:
    """Resolve the same record key for LBH readers and writers."""
    if type(parallel) is not bool:
        raise TypeError("parallel must be boolean")
    try:
        return LBH_METHODS[potential_str.upper(), parallel]
    except KeyError:
        raise ValueError("LBH requires LJ or tapered OP") from None


def _record_method(method: str, potential: str, *, reading: bool = False) -> str:
    """Validate before opening a record path, including its potential family."""
    method = method.lower()
    if reading and method in LEGACY_BH_METHODS:
        return method
    if method not in ALLOWED_METHODS:
        raise ValueError(f"Unknown or retired method {method!r}. Expected {sorted(ALLOWED_METHODS)}")
    for (family, _), key in LBH_METHODS.items():
        if method == key and family != potential.upper():
            raise ValueError(f"{method} requires potential {family}")
    return method


def transform_LJwales_to_numpy():
    '''
    Reads the txt-like files from https://www-wales.ch.cam.ac.uk/~wales/CCD/jon/structures/LJ/tables.150.html and saves them as numpy arrays for easier access. No need to run, since this has been done once.
    '''
    for i in range(3, 151):
        data = np.loadtxt(fr"data\LJ_data_wales\{i}", usecols=(0, 1, 2), dtype=np.float64)
        np.save(WALES_DIR / f"{i}.npy", data)

def read_LJwales_data(atom_count:int):
    '''
    https://www-wales.ch.cam.ac.uk/~wales/CCD/jon/structures/LJ/tables.150.html

    :param int atom_count: 
        For which amount of atoms the function reads the coordinates as reported by the source.
    :returns np.ndarray (Nx3): 
        The coordinates leading to minimum Lennard-Jones potential as reported by the source.
    '''
    if atom_count != int(atom_count):
        raise ValueError(f"The atom count to be loaded should be an integer value, it was {atom_count}.")
    if atom_count > 150 or atom_count < 1:
        raise FileNotFoundError(f"Only cluster sizes from 1 to 150 atoms are available for this function, you tried {atom_count}.")

    #Atom count of 1 or 2 is not included in the Wales data, but elementary, so it will return the solutions to avoid errors.
    if atom_count == 2:
        return np.array([[0,0,0],[1.122462048309373,0,0]], dtype=np.float64)
    if atom_count == 1:
        return np.array([[0,0,0]], dtype=np.float64)

    return np.load(WALES_DIR / f"{atom_count}.npy")


def get_potential_func(potential_str: str, potential_parameters: tuple):
    """Build and return the potential energy function for 'LJ' or 'OP', based on information passed to the highscores function."""
    if potential_str.upper() == "LJ":
        if len(potential_parameters) != 2:
            raise ValueError("The Lennard-Jones potential should get 2 parameters")
        return make_lennard_jones_potential(potential_parameters[0], potential_parameters[1])
    if potential_str.upper() == "OP":
        if len(potential_parameters) != 2:
            raise ValueError("The Oscillating-Pair potential should get 2 parameters")
        return make_tapered_oscillating_pair_potential(potential_parameters[0], potential_parameters[1])
    raise ValueError("Choose either 'LJ' (Lennard-Jones) or 'OP' (Oscillating Pair) potential.")


def append_log(log_path: str, line: str):
    """Append a single line to a chronological log file.
    Creates parent folders if needed."""
    parent = os.path.dirname(log_path)
    #Any non-empty string evaluates to True, otherwise False
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as file:
        file.write(line + "\n")


def update_atom_count_log(log_path: str, atom_count: int, line: str):
    """Write 'line' at line number 'atom_count' (starting from one). 
    Adds earlier lines if needed. Used for atom-count ordered log file."""
    parent = os.path.dirname(log_path)

    #Any non-empty string evaluates to True, otherwise False
    if parent:
        os.makedirs(parent, exist_ok=True)

    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            lines = [ln.rstrip("\r\n") for ln in f.readlines()]
    else:
        lines = []

    while len(lines) < atom_count:
        lines.append("")

    lines[atom_count - 1] = line

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

class DeferredKeyboardInterrupt:
    """Delays KeyboardInterrupt (SIGINT) until the writing block of the highscores function is finished.
    Ensures database integrity if the user uses keyboard-interrupts halfway through writing. """
    def __enter__(self):
        self.signal_received = False
        self.old_handler = signal.getsignal(signal.SIGINT)

        def handler(sig, frame):
            self.signal_received = (sig, frame)
            print("\nKeyboardInterrupt received — finishing saving records before exiting...")

        signal.signal(signal.SIGINT, handler)

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal(signal.SIGINT, self.old_handler)
        if self.signal_received and callable(self.old_handler):
            self.old_handler(*self.signal_received)

def highscores(
    new_data: np.ndarray,
    method_str: str,
    potential_str: str,
    potential_parameters: tuple,
    extra_info: str,
    tol=1e-5
    ) -> tuple:
    '''
    Checks if the input coordinates are a new highscore (either overall, or with that GO), and if so logs it. Saves the coordinates and keeps track of both a chronological log file and one ordered by cluster size.

    :param np.ndarray  (n,3) new_data:
        The newly obtained minimum to be compared to previously calculated local/global minima.
    :param str method_str:
        The global optimisation method used. Must be one of
        the methods defined in ALLOWED_METHODS.
    :param literal, "LJ" or "OP", "raw_OP" potential_str:
        Specifies the potential type for which the minimum was found. Either Lennard-Jones or Oscillating Pair
    :param tuple, (epsilon, sigma) or (frequency, phase shift) potential_parameters:
        The parameters of the potential for which the minimum was found. For Lennard-Jones (1,1) is standard, for Oscillating Pair the parameters are more important
    :param str extra_info:
        A string of extra information that will be written at the end of the line inthe log files. Including things like execution time, the local optimizer used, other parameters etc.
    :param float, default=1e-12 tol:
        The difference by which a new minimum must beat an old minimum to be counted. To avoid floating-point error playing a significant role.
    :return tuple (bool, bool, bool, bool):
        In the following order: (global record broken, method's record broken, first overall try, first method's try, Wales record broken)
    '''

    coords = np.asarray(new_data, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 1:
        raise ValueError(f"Expected (N, 3) array with N > 0, got {coords.shape}.")
    potential_parameters = tuple(potential_parameters)

    n_atoms = coords.shape[0]
    method_str = _record_method(method_str, potential_str)
    pot_func = get_potential_func(potential_str, potential_parameters)
    new_energy = cluster_potential(coords, pot_func)

    #Example: Folder for Lennard-Jones cluster with epsilon=sigma=1 will be called \LJ\1.0_1.0\
    param_tag = "_".join(str(float(p)) for p in potential_parameters)
    potential_tag = f"{potential_str.upper()}"

    #Avoid users from ending lines by removing \n and \r\n and \r
    extra_info = " ".join(extra_info.splitlines())

    #Base folder for this potential and the parameter pair
    param_dir = RECORDS_DIR / potential_tag / param_tag
    methods_dir = param_dir / "methods"

    #File paths for actual npy files
    overall_npy = param_dir / "overall" / f"{n_atoms}.npy"
    method_npy = methods_dir / method_str / f"{n_atoms}.npy"

    #File paths for the log files
    overall_chrono_log = param_dir / "overall.log"
    overall_by_n_log = param_dir / "overall_by_N.log"
    method_chrono_log = methods_dir / f"{method_str}.log"
    method_by_n_log = methods_dir / f"{method_str}_by_N.log"



    #If an KeyboardInterrupt is called during the writing it will be delayed until all writing is finished,
    # to guarantee database integrity and log-vs-npy file parity.
    with DeferredKeyboardInterrupt():

        #To avoid race conditions when multiple optimizers are running, the following block of code is locked.
        #This means that it can only be executed by one core at any time. 
        os.makedirs(RECORDS_DIR, exist_ok=True)
        with FileLock(str(RECORDS_LOCK)):
            prev_overall_energy = float(cluster_potential(np.load(overall_npy), pot_func)) if os.path.exists(overall_npy) else None
            prev_method_energy = float(cluster_potential(np.load(method_npy), pot_func)) if os.path.exists(method_npy) else None

            current_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

            first_ever_overall = prev_overall_energy is None
            first_ever_method = prev_method_energy is None
            broke_method = (prev_method_energy is None) or (new_energy < prev_method_energy - tol)
            broke_overall = (prev_overall_energy is None) or (new_energy < prev_overall_energy - tol)
            broke_wales = False

            #If it is the first time running this set of parameters with the potential, all directories need to be made
            if first_ever_overall:
                os.makedirs(os.path.dirname(overall_npy), exist_ok=True)
                os.makedirs(os.path.dirname(method_npy), exist_ok=True)
                np.save(overall_npy, coords)
                np.save(method_npy, coords)

                print(f"We have our first attempt for the current configuration, so kinda a record (N={n_atoms}, {potential_tag}_{param_tag}, {method_str}): E = {new_energy:.10f}", flush=True)
                line = f"{current_time:^20} | N={n_atoms:4d} | {potential_tag}_{param_tag:<15} | E = {new_energy:18.10f} | method = {method_str:<20} | {'':25} | {'FIRST ATTEMPT':^22} | {extra_info}"
                append_log(overall_chrono_log, line)
                update_atom_count_log(overall_by_n_log, n_atoms, line)
                append_log(method_chrono_log, line)
                update_atom_count_log(method_by_n_log, n_atoms, line)

            #If it is the first time this method tries these parameters, only the methods directories need to be created
            elif first_ever_method:
                os.makedirs(os.path.dirname(method_npy), exist_ok=True)
                np.save(method_npy, coords)

                print(f"We have our first attempt for the current method, so kinda a method record (N={n_atoms}, {potential_tag}_{param_tag}, {method_str}): E = {new_energy:.10f}", flush=True)
                line = f"{current_time:^20} | N={n_atoms:4d} | {potential_tag}_{param_tag:<15} | E = {new_energy:18.10f} | method = {method_str:<20} | {'':25} | {'FIRST ATTEMPT (METHOD)':^22} | {extra_info}"
                append_log(method_chrono_log, line)
                update_atom_count_log(method_by_n_log, n_atoms, line)

                if broke_overall:
                    os.makedirs(os.path.dirname(overall_npy), exist_ok=True)
                    np.save(overall_npy, coords)
                    print(f"We broke our own overall record!! ({method_str}, N={n_atoms}): E = {new_energy:.10f} (prev: {prev_overall_energy:.8f})", flush=True)
                    prev_str = f"prev = {prev_overall_energy:18.10f}"
                    overall_line = f"{current_time:^20} | N={n_atoms:4d} | {potential_tag}_{param_tag:<15} | E = {new_energy:18.10f} | method = {method_str:<20} | {prev_str:<25} | {'OVERALL BEST':^22} | {extra_info}"
                    append_log(overall_chrono_log, overall_line)
                    update_atom_count_log(overall_by_n_log, n_atoms, overall_line)

            #Otherwise no directories need to be made
            else:
                if broke_method:
                    os.makedirs(os.path.dirname(method_npy), exist_ok=True)
                    np.save(method_npy, coords)
                    print(f"We broke our own record with this method ({method_str}, N={n_atoms}): E = {new_energy:.10f} (prev: {prev_method_energy:.8f})", flush=True)
                    prev_str = f"prev = {prev_method_energy:18.10f}"
                    method_line = f"{current_time:^20} | N={n_atoms:4d} | {potential_tag}_{param_tag:<15} | E = {new_energy:18.10f} | method = {method_str:<20} | {prev_str:<25} | {'METHOD BEST':^22} | {extra_info}"
                    append_log(method_chrono_log, method_line)
                    update_atom_count_log(method_by_n_log, n_atoms, method_line)

                if broke_overall:
                    os.makedirs(os.path.dirname(overall_npy), exist_ok=True)
                    np.save(overall_npy, coords)
                    print(f"We broke our own overall record!! ({method_str}, N={n_atoms}): E = {new_energy:.10f} (prev: {prev_overall_energy:.8f})", flush=True)
                    prev_str = f"prev = {prev_overall_energy:18.10f}"
                    overall_line = f"{current_time:^20} | N={n_atoms:4d} | {potential_tag}_{param_tag:<15} | E = {new_energy:18.10f} | method = {method_str:<20} | {prev_str:<25} | {'OVERALL BEST':^22} | {extra_info}"
                    append_log(overall_chrono_log, overall_line)
                    update_atom_count_log(overall_by_n_log, n_atoms, overall_line)

            if potential_str.upper() == "LJ" and n_atoms <= 150 and potential_parameters == (1, 1):
                wales_coords = read_LJwales_data(n_atoms)
                wales_energy = float(cluster_potential(wales_coords, pot_func))
                broke_wales = new_energy < wales_energy - tol

                if broke_wales:
                    print(f"We broke the Wales datasets record!!!!!! (Wales LJ N={n_atoms}, {method_str}): E = {new_energy:.10f} < {wales_energy:.10f}", flush=True)
                    wales_str = f"wales = {wales_energy:17.10f}"
                    wales_line = f"{current_time:^20} | N={n_atoms:4d} | {potential_tag}_{param_tag:<15} | E = {new_energy:18.10f} | method = {method_str:<20} | {wales_str:<25} | {'BEAT WALES':^22} | {extra_info}"
                    append_log(overall_chrono_log, wales_line)
                    update_atom_count_log(overall_by_n_log, n_atoms, wales_line)
                    append_log(method_chrono_log, wales_line)
                    update_atom_count_log(method_by_n_log, n_atoms, wales_line)

        return broke_overall, broke_method, first_ever_overall, first_ever_method, broke_wales


def read_database(n_atoms, potential_str, potential_parameters, method_str=None):
    '''
    Reads the atom coordinate array from the database.

    :param int n_atoms:
        The atom count for which the array should be loaded
    :param str potential_str:
        A string describing the potential type, should be in ALLOWED_POTENTIALS
    :param tuple potential_parameters:
        A tuple for the parameters of the potential function, such as epsilon and sigma for Lennard-Jones
    :param str, default=None method_str:
        If None, loads the overall best values. Legacy BH records remain readable. If a method is supplied, it will only consider the records for that specific method.
    :returns np.ndarray:
        The coordinates which are our current best guess at a global minimum for the above parameters.
    '''

    if potential_str not in ALLOWED_POTENTIALS:
        raise ValueError(f"Choose allowed potential type, it was {potential_str}.")
    if method_str is not None:
        method_str = _record_method(method_str, potential_str, reading=True)

    param_tag = "_".join(str(float(p)) for p in potential_parameters)
    potential_tag = f"{potential_str.upper()}"

    if method_str is None:
        return np.load(RECORDS_DIR / potential_tag / param_tag / "overall" / f"{n_atoms}.npy")
    else:
        return np.load(RECORDS_DIR / potential_tag / param_tag / "methods" / method_str / f"{n_atoms}.npy")


if __name__ == "__main__":
    from src.main_code.local_optimizers.bfgs import LBFGS
    from src.main_code.potentials_calculations import lennard_jones_derivative, lennard_jones_potential
    from data.data_handling import highscores

   

    for i in range(10):
        for j in range(5, 51):
            coords = np.random.random((j, 3))
            opt_coords = LBFGS(coords, lennard_jones_derivative, lennard_jones_potential)
            highscores(opt_coords, "pure_lbfgs", "LJ", (1, 1), "Initial highscores function testing, using LBFGS")