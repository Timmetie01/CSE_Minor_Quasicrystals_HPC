import data.data_handling
import numpy as np
import pytest, math, json
from data.data_handling import read_LJwales_data, RECORDS_DIR, get_potential_func
from src.main_code.potentials_calculations import cluster_potential
from scipy.spatial.distance import pdist
from datetime import datetime
from pathlib import Path
from data.data_handling import ALLOWED_METHODS, ALLOWED_POTENTIALS, BENCHMARKS_DIR

REQUIRED_KEYS = {
    "run_id",
    "timestamp",
    "hardware_id",
    "slurm_partition",
    "hostname",
    "method",
    "local_optimizer",
    "potential",
    "potential_parameters",
    "n_atoms",
    "n_workers",
    "n_nodes",
    "seed",
    "budget_type",
    "budget_limit",
    "final_energy",
    "energy_per_atom",
    "target_energy",
    "energy_gap",
    "solved",
    "runtime_s",
    "total_evaluations",
    "time_to_best_s",
    "evals_to_best",
    "principal_inertia",
    "hyperparams",
    "history",
}

def test_data_log_validity():
    pass

def test_LJ_wales_correctness():
    assert np.all(read_LJwales_data(1) == np.array([0,0,0]))
    
    assert np.all(read_LJwales_data(10) == np.array([
    [-0.112678561569957,   1.154350068036701,  -0.194840194577019],
    [ 0.455529927957375,  -0.141698933988423,   1.074987039970359],
    [-1.076845089999501,  -0.472850203002737,  -0.000759561321676],
    [ 0.772283646029137,   0.650565133523509,   0.318426126854726],
    [-0.156611774846419,  -0.917108951862921,   0.505406908904027],
    [-0.704034080497556,   0.331528029107990,  -0.717967548406147],
    [ 0.749396644213383,  -0.438279561655135,   0.048302291736783],
    [-0.145155893839899,  -0.631595300103604,  -0.579684879295956],
    [ 0.417694325594403,   0.318313250559209,  -0.692983073948749],
    [-0.199579143040966,   0.146776469285409,   0.239112890083651]]))


def extract_energy(line: str) -> float:
    for part in line.split("|"):
        part = part.strip()
        if part.startswith("E =") or part.startswith("E="):
            return float(part.split("=")[1])
    raise ValueError(f"No 'E =' field found in line: {line}")

def test_records_database_integrity():
    if not RECORDS_DIR.exists():
        pytest.skip("data/records does not exist yet.")

    #No leftover Git conflict markers in any log file
    for log_file in RECORDS_DIR.rglob("*.log"):
        text = log_file.read_text(encoding="utf-8")
        assert "<<<<<<<" not in text and ">>>>>>>" not in text, (
            f"Unresolved Git conflict markers found in {log_file}"
        )

    for potential_dir in RECORDS_DIR.iterdir():
        if not potential_dir.is_dir():
            continue
        assert potential_dir.name in data.data_handling.ALLOWED_POTENTIALS, f"Unexpected potential folder: {potential_dir}"

        for param_dir in potential_dir.iterdir():
            if not param_dir.is_dir():
                continue
            params = tuple(float(p) for p in param_dir.name.split("_"))
            pot_func = get_potential_func(potential_dir.name, params)

            # Check directory naming under methods/
            methods_dir = param_dir / "methods"
            method_dirs = []
            if methods_dir.exists():
                for d in methods_dir.iterdir():
                    if d.is_dir():
                        assert d.name in data.data_handling.ALLOWED_METHODS, f"Unknown method folder: {d}"
                        method_dirs.append(d)

            # Collect all (npy_folder, by_n_log) pairs
            pairs = [(param_dir / "overall", param_dir / "overall_by_N.log")]
            for m_dir in method_dirs:
                pairs.append((m_dir, methods_dir / f"{m_dir.name}_by_N.log"))

            energies_by_folder = {}  # folder_name -> {n_atoms: actual_energy}

            for npy_dir, by_n_log in pairs:
                if not npy_dir.exists() and not by_n_log.exists():
                    continue

                assert by_n_log.exists(), f"Missing {by_n_log} for {npy_dir}"
                lines = by_n_log.read_text(encoding="utf-8").splitlines()
                logged_ns = set()
                folder_energies = {}

                for idx, line in enumerate(lines):
                    n_atoms = idx + 1
                    if not line.strip():
                        continue
                    logged_ns.add(n_atoms)

                    npy_path = npy_dir / f"{n_atoms}.npy"
                    assert npy_path.exists(), f"Line {n_atoms} in {by_n_log} has no matching {npy_path}"

                    coords = np.load(npy_path)
                    #Physical validity checks
                    assert coords.shape == (n_atoms, 3), f"{npy_path}: expected ({n_atoms}, 3), got {coords.shape}"
                    assert np.isfinite(coords).all(), f"{npy_path} contains NaN or Inf!"
                    if n_atoms >= 2:
                        assert pdist(coords).min() > 1e-4, f"{npy_path} has overlapping atoms!"

                    actual_e = float(cluster_potential(coords, pot_func))
                    logged_e = extract_energy(line)
                    assert actual_e == pytest.approx(logged_e, abs=1e-9), (
                        f"{by_n_log} line {n_atoms}: log E={logged_e} != actual E={actual_e}"
                    )
                    folder_energies[n_atoms] = actual_e

                #Ensure no unlogged .npy files exist
                if npy_dir.exists():
                    npy_ns = {int(p.stem) for p in npy_dir.glob("*.npy")}
                    assert npy_ns == logged_ns, f"Orphan .npy or missing log lines in {npy_dir}"

                energies_by_folder[npy_dir.name] = folder_energies

            #Cross-check: overall must be <= every method, and at least one method must equal overall
            overall_e = energies_by_folder.get("overall", {})
            method_energy_dicts = [v for k, v in energies_by_folder.items() if k != "overall"]

            for n_atoms, e_oa in overall_e.items():
                matching_methods = [
                    m_e[n_atoms] for m_e in method_energy_dicts if n_atoms in m_e
                ]
                assert matching_methods, f"overall/{n_atoms}.npy exists, but no method has N={n_atoms}"
                assert e_oa <= min(matching_methods) + 1e-9, (
                    f"overall/{n_atoms}.npy ({e_oa}) is worse than best method ({min(matching_methods)})"
                )
                assert e_oa == pytest.approx(min(matching_methods), abs=1e-9), (
                    f"overall/{n_atoms}.npy ({e_oa}) doesn't match any method's best ({min(matching_methods)})"
                )




def _is_finite_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_record(path: Path, benchmark_root: Path) -> list[str]:
    errors: list[str] = []
    rel = path.relative_to(benchmark_root)

    # 1. Valid JSON
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{rel}: invalid JSON ({exc})"]

    if not isinstance(data, dict):
        return [f"{rel}: root JSON value is not an object"]

    # 2. Required keys
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        errors.append(f"{rel}: missing keys {sorted(missing)}")
        return errors  # stop early if schema is broken

    # 3. Allowed enums & non-empty metadata
    method = str(data["method"])
    potential = str(data["potential"])
    if method not in ALLOWED_METHODS:
        errors.append(f"{rel}: invalid method '{method}'")
    if potential not in {p.upper() for p in ALLOWED_POTENTIALS}:
        errors.append(f"{rel}: invalid potential '{potential}'")
    if data["budget_type"] not in {"time", "evals"}:
        errors.append(f"{rel}: invalid budget_type '{data['budget_type']}'")

    for str_key in ("run_id", "local_optimizer", "hardware_id", "slurm_partition", "hostname"):
        if not isinstance(data[str_key], str) or not data[str_key].strip():
            errors.append(f"{rel}: '{str_key}' is empty or not a string ({data[str_key]!r})")

    try:
        datetime.fromisoformat(data["timestamp"])
    except Exception:
        errors.append(f"{rel}: invalid ISO timestamp {data['timestamp']!r}")

    # 4. Directory placement & filename consistency
    # Expected: <POT>_<params>/N_<n_atoms>/<method>/<YYYYMMDD_HHMMSS>_<seed|noseed>_<run_id>.json
    parts = rel.parts
    if len(parts) != 4:
        errors.append(f"{rel}: expected depth 4 (<pot_dir>/N_<n>/<method>/<file>.json), got {len(parts)}")
    else:
        pot_dir, n_dir, method_dir, fname = parts
        params = data["potential_parameters"]
        if not isinstance(params, list) or not params or not all(_is_finite_num(p) for p in params):
            errors.append(f"{rel}: invalid potential_parameters {params!r}")
        else:
            expected_pot_dir = f"{potential}_{'_'.join(str(p) for p in params)}"
            if pot_dir != expected_pot_dir:
                errors.append(f"{rel}: folder '{pot_dir}' != expected '{expected_pot_dir}'")

        if n_dir != f"N_{data['n_atoms']}":
            errors.append(f"{rel}: folder '{n_dir}' != expected 'N_{data['n_atoms']}'")
        if method_dir != method:
            errors.append(f"{rel}: folder '{method_dir}' != expected '{method}'")

        seed_tag = f"seed{data['seed']}" if data["seed"] is not None else "noseed"
        if not fname.endswith(f"_{seed_tag}_{data['run_id']}.json"):
            errors.append(f"{rel}: filename '{fname}' does not match seed='{seed_tag}' / run_id='{data['run_id']}'")

    # 5. Numeric sanity checks
    n_atoms = data["n_atoms"]
    if not isinstance(n_atoms, int) or isinstance(n_atoms, bool) or n_atoms < 2:
        errors.append(f"{rel}: invalid n_atoms {n_atoms!r}")

    for pos_key in ("n_workers", "n_nodes"):
        v = data[pos_key]
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            errors.append(f"{rel}: invalid {pos_key} {v!r}")

    for num_key in ("budget_limit", "runtime_s"):
        if not _is_finite_num(data[num_key]) or data[num_key] <= 0:
            errors.append(f"{rel}: invalid {num_key} {data[num_key]!r}")

    if not _is_finite_num(data["total_evaluations"]) or data["total_evaluations"] < 0:
        errors.append(f"{rel}: invalid total_evaluations {data['total_evaluations']!r}")

    if not _is_finite_num(data["final_energy"]) or not _is_finite_num(data["energy_per_atom"]):
        errors.append(f"{rel}: non-finite final_energy or energy_per_atom")
    elif isinstance(n_atoms, int) and n_atoms > 0:
        expected_epa = data["final_energy"] / n_atoms
        if not math.isclose(data["energy_per_atom"], expected_epa, rel_tol=1e-9, abs_tol=1e-12):
            errors.append(f"{rel}: energy_per_atom mismatch ({data['energy_per_atom']} vs {expected_epa})")

    # Target energy / gap / solved consistency
    if data["target_energy"] is not None:
        if not _is_finite_num(data["target_energy"]) or not _is_finite_num(data["energy_gap"]):
            errors.append(f"{rel}: non-finite target_energy or energy_gap")
        else:
            expected_gap = data["final_energy"] - data["target_energy"]
            if not math.isclose(data["energy_gap"], expected_gap, rel_tol=1e-9, abs_tol=1e-12):
                errors.append(f"{rel}: energy_gap mismatch ({data['energy_gap']} vs {expected_gap})")
        if not isinstance(data["solved"], bool):
            errors.append(f"{rel}: 'solved' should be bool when target_energy is set, got {data['solved']!r}")

    # Principal moments of inertia (3 non-negative sorted floats)
    inertia = data["principal_inertia"]
    if not isinstance(inertia, list) or len(inertia) != 3 or not all(_is_finite_num(x) and x >= -1e-9 for x in inertia):
        errors.append(f"{rel}: invalid principal_inertia {inertia!r}")
    elif inertia != sorted(inertia):
        errors.append(f"{rel}: principal_inertia is not sorted ascending: {inertia}")

    if not isinstance(data["hyperparams"], dict):
        errors.append(f"{rel}: hyperparams is not a dict")

    # 6. History checks
    history = data["history"]
    if not isinstance(history, list):
        errors.append(f"{rel}: history is not a list")
    elif history:
        prev_t, prev_ev = -math.inf, -1
        for i, entry in enumerate(history):
            if not isinstance(entry, dict) or not {"elapsed_s", "evals", "energy"}.issubset(entry.keys()):
                errors.append(f"{rel}: history[{i}] missing required fields")
                break
            t_el, ev, en = entry["elapsed_s"], entry["evals"], entry["energy"]
            if not (_is_finite_num(t_el) and _is_finite_num(ev) and _is_finite_num(en)):
                errors.append(f"{rel}: history[{i}] has non-finite value {entry}")
                break
            if t_el < prev_t - 1e-6:
                errors.append(f"{rel}: history elapsed_s goes backwards at index {i} ({t_el} < {prev_t})")
            if ev < prev_ev:
                errors.append(f"{rel}: history evals goes backwards at index {i} ({ev} < {prev_ev})")
            prev_t, prev_ev = t_el, ev

        best_entry = min(history, key=lambda item: item["energy"])
        if not math.isclose(data["time_to_best_s"], best_entry["elapsed_s"], rel_tol=1e-9, abs_tol=1e-9):
            errors.append(f"{rel}: time_to_best_s mismatch vs min-energy history entry")
        if data["evals_to_best"] != int(best_entry["evals"]):
            errors.append(f"{rel}: evals_to_best mismatch vs min-energy history entry")

    return errors


def validate_database(benchmark_root: Path = BENCHMARKS_DIR) -> tuple[int, list[str]]:
    json_files = sorted(benchmark_root.rglob("*.json"))
    all_errors: list[str] = []
    seen_ids: dict[str, Path] = {}

    for path in json_files:
        all_errors.extend(validate_record(path, benchmark_root))
        try:
            run_id = json.loads(path.read_text(encoding="utf-8")).get("run_id")
            if run_id in seen_ids:
                all_errors.append(f"Duplicate run_id '{run_id}': {seen_ids[run_id]} and {path}")
            elif run_id is not None:
                seen_ids[run_id] = path
        except Exception:
            pass

    return len(json_files), all_errors


def test_benchmark_database_integrity():
    count, errors = validate_database(BENCHMARKS_DIR)
    assert count > 0, f"No JSON files found in {BENCHMARKS_DIR}"
    assert not errors, f"Found {len(errors)} integrity error(s):\n" + "\n".join(errors)


if __name__ == "__main__":
    count, errors = validate_database(BENCHMARKS_DIR)
    print(f"Checked {count} benchmark JSON file(s) in '{BENCHMARKS_DIR}'.")
    if errors:
        print(f"FAILED with {len(errors)} error(s):")
        for err in errors:
            print("  -", err)
        raise SystemExit(1)
    print("OK: All benchmark files passed integrity checks.")


def diagnose_records_database():
    if not RECORDS_DIR.exists():
        print(f"RECORDS_DIR does not exist: {RECORDS_DIR}")
        return

    errors = []

    # 1. Conflict markers
    for log_file in RECORDS_DIR.rglob("*.log"):
        text = log_file.read_text(encoding="utf-8")
        if "<<<<<<<" in text or ">>>>>>>" in text:
            errors.append(f"[CONFLICT] Unresolved Git conflict markers in {log_file}")

    for potential_dir in RECORDS_DIR.iterdir():
        if not potential_dir.is_dir():
            continue
        if potential_dir.name not in data.data_handling.ALLOWED_POTENTIALS:
            errors.append(f"[DIR] Unexpected potential folder: {potential_dir}")
            continue

        for param_dir in potential_dir.iterdir():
            if not param_dir.is_dir():
                continue
            try:
                params = tuple(float(p) for p in param_dir.name.split("_"))
                pot_func = get_potential_func(potential_dir.name, params)
            except Exception as e:
                errors.append(f"[PARAM] Failed parsing {param_dir}: {e}")
                continue

            methods_dir = param_dir / "methods"
            method_dirs = []
            if methods_dir.exists():
                for d in methods_dir.iterdir():
                    if d.is_dir():
                        if d.name not in data.data_handling.ALLOWED_METHODS:
                            errors.append(f"[DIR] Unknown method folder: {d}")
                        else:
                            method_dirs.append(d)

            pairs = [(param_dir / "overall", param_dir / "overall_by_N.log")]
            for m_dir in method_dirs:
                pairs.append((m_dir, methods_dir / f"{m_dir.name}_by_N.log"))

            energies_by_folder = {}

            for npy_dir, by_n_log in pairs:
                if not npy_dir.exists() and not by_n_log.exists():
                    continue

                if not by_n_log.exists():
                    errors.append(f"[MISSING LOG] Missing {by_n_log} for {npy_dir}")
                    continue

                lines = by_n_log.read_text(encoding="utf-8").splitlines()
                logged_ns = set()
                folder_energies = {}

                for idx, line in enumerate(lines):
                    n_atoms = idx + 1
                    if not line.strip():
                        continue
                    logged_ns.add(n_atoms)

                    npy_path = npy_dir / f"{n_atoms}.npy"
                    if not npy_path.exists():
                        errors.append(f"[MISSING NPY] {by_n_log} line {n_atoms} has no {npy_path}")
                        continue

                    coords = np.load(npy_path)
                    if coords.shape != (n_atoms, 3):
                        errors.append(f"[SHAPE] {npy_path}: expected ({n_atoms}, 3), got {coords.shape}")
                        continue
                    if not np.isfinite(coords).all():
                        errors.append(f"[NAN/INF] {npy_path} contains NaN or Inf!")
                        continue
                    if n_atoms >= 2 and pdist(coords).min() <= 1e-4:
                        errors.append(f"[OVERLAP] {npy_path} has overlapping atoms (min dist={pdist(coords).min():.2e})!")

                    actual_e = float(cluster_potential(coords, pot_func))
                    try:
                        logged_e = extract_energy(line)
                        if actual_e != pytest.approx(logged_e, abs=1e-9):
                            errors.append(
                                f"[ENERGY MISMATCH] {by_n_log} line {n_atoms}: "
                                f"log E={logged_e:.10f} != actual E={actual_e:.10f} (diff={abs(actual_e - logged_e):.2e})"
                            )
                    except Exception as e:
                        errors.append(f"[PARSE ERROR] Could not extract energy from {by_n_log} line {n_atoms}: {line!r} ({e})")

                    folder_energies[n_atoms] = actual_e

                if npy_dir.exists():
                    npy_ns = {int(p.stem) for p in npy_dir.glob("*.npy")}
                    only_in_npy = sorted(npy_ns - logged_ns)
                    only_in_log = sorted(logged_ns - npy_ns)
                    if only_in_npy:
                        errors.append(f"[ORPHAN NPY] {npy_dir} has unlogged .npy files for N={only_in_npy}")
                    if only_in_log:
                        errors.append(f"[ORPHAN LOG] {by_n_log} has log lines without .npy for N={only_in_log}")

                energies_by_folder[npy_dir.name] = folder_energies

            # Overall vs methods cross-check
            overall_e = energies_by_folder.get("overall", {})
            method_energy_dicts = {k: v for k, v in energies_by_folder.items() if k != "overall"}

            for n_atoms, e_oa in overall_e.items():
                matching = {m: m_e[n_atoms] for m, m_e in method_energy_dicts.items() if n_atoms in m_e}
                if not matching:
                    errors.append(f"[NO METHOD] {param_dir.name}/overall/{n_atoms}.npy exists, but no method has N={n_atoms}")
                    continue
                best_method = min(matching, key=matching.get)
                best_m_e = matching[best_method]
                if e_oa > best_m_e + 1e-9:
                    errors.append(
                        f"[OVERALL WORSE] {param_dir.name} N={n_atoms}: overall E={e_oa:.10f} > {best_method} E={best_m_e:.10f}"
                    )
                elif e_oa != pytest.approx(best_m_e, abs=1e-9):
                    errors.append(
                        f"[OVERALL MISMATCH] {param_dir.name} N={n_atoms}: overall E={e_oa:.10f} != best method ({best_method}) E={best_m_e:.10f}"
                    )

    print(f"\n=== DATABASE DIAGNOSTIC REPORT: {len(errors)} issue(s) found ===")
    for i, err in enumerate(errors, 1):
        print(f"{i:3d}. {err}")


def diagnose_benchmarks_database(benchmark_root: Path = BENCHMARKS_DIR) -> None:
    """
    Scans BENCHMARKS_DIR and prints a categorized diagnostic report of any
    corrupted, misplaced, duplicate, or inconsistent JSON benchmark records.
    """
    if not benchmark_root.exists():
        print(f"BENCHMARKS_DIR does not exist: {benchmark_root}")
        return

    allowed_potentials_upper = {p.upper() for p in ALLOWED_POTENTIALS}
    errors: list[str] = []
    seen_ids: dict[str, Path] = {}
    total_files = 0

    # 1. Check top-level structure & non-JSON clutter
    for item in sorted(benchmark_root.iterdir()):
        if not item.is_dir():
            errors.append(f"[STRAY FILE] Unexpected file at root: {item}")
            continue
        # Expected: <POT>_<p1>_<p2>...
        parts = item.name.split("_", 1)
        if parts[0].upper() not in allowed_potentials_upper:
            errors.append(f"[DIR] Unexpected potential folder: {item}")

    # 2. Scan every JSON file recursively
    for json_path in sorted(benchmark_root.rglob("*.json")):
        total_files += 1
        rel = json_path.relative_to(benchmark_root)

        # Conflict markers check (before JSON parsing so it gives a clear hint)
        try:
            raw_text = json_path.read_text(encoding="utf-8")
        except Exception as e:
            errors.append(f"[READ ERROR] Cannot read {rel}: {e}")
            continue

        if "<<<<<<<" in raw_text or ">>>>>>>" in raw_text:
            errors.append(f"[CONFLICT] Unresolved Git conflict markers in {rel}")
            continue

        # JSON syntax check
        try:
            data = json.loads(raw_text)
        except Exception as e:
            errors.append(f"[INVALID JSON] {rel}: {e}")
            continue

        if not isinstance(data, dict):
            errors.append(f"[INVALID JSON] {rel}: root element is not a JSON object")
            continue

        # Schema completeness check
        missing = sorted(REQUIRED_KEYS - set(data.keys()))
        if missing:
            errors.append(f"[MISSING KEYS] {rel}: missing {missing}")
            continue

        # Duplicate run_id check
        run_id = data["run_id"]
        if run_id in seen_ids:
            errors.append(f"[DUPLICATE ID] run_id='{run_id}' in both {seen_ids[run_id].relative_to(benchmark_root)} and {rel}")
        else:
            seen_ids[run_id] = json_path

        # Enum & metadata checks
        method = str(data["method"])
        potential = str(data["potential"])
        if method not in ALLOWED_METHODS:
            errors.append(f"[METHOD] {rel}: unknown method '{method}'")
        if potential not in allowed_potentials_upper:
            errors.append(f"[POTENTIAL] {rel}: unknown potential '{potential}'")
        if data["budget_type"] not in {"time", "evals"}:
            errors.append(f"[BUDGET] {rel}: invalid budget_type '{data['budget_type']}'")

        for key in ("run_id", "local_optimizer", "hardware_id", "slurm_partition", "hostname"):
            val = data[key]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"[EMPTY META] {rel}: '{key}' is empty or invalid ({val!r})")

        try:
            datetime.fromisoformat(data["timestamp"])
        except Exception:
            errors.append(f"[TIMESTAMP] {rel}: invalid ISO timestamp {data['timestamp']!r}")

        # Folder path & filename alignment
        rel_parts = rel.parts
        if len(rel_parts) != 4:
            errors.append(f"[PATH DEPTH] {rel}: expected <POT_params>/N_<n>/<method>/<file>.json, got depth {len(rel_parts)}")
        else:
            pot_dir, n_dir, method_dir, fname = rel_parts
            params = data["potential_parameters"]
            if not isinstance(params, list) or not params or not all(_is_finite_num(p) for p in params):
                errors.append(f"[PARAMS] {rel}: invalid potential_parameters {params!r}")
            else:
                expected_pot_dir = f"{potential}_{'_'.join(str(p) for p in params)}"
                if pot_dir != expected_pot_dir:
                    errors.append(f"[PATH MISMATCH] {rel}: folder '{pot_dir}' != expected '{expected_pot_dir}'")
            if n_dir != f"N_{data['n_atoms']}":
                errors.append(f"[PATH MISMATCH] {rel}: folder '{n_dir}' != expected 'N_{data['n_atoms']}'")
            if method_dir != method:
                errors.append(f"[PATH MISMATCH] {rel}: folder '{method_dir}' != expected '{method}'")

            seed_tag = f"seed{data['seed']}" if data["seed"] is not None else "noseed"
            if not fname.endswith(f"_{seed_tag}_{run_id}.json"):
                errors.append(f"[FILENAME] {rel}: '{fname}' does not end with '_{seed_tag}_{run_id}.json'")

        # Numeric sanity & physics consistency
        n_atoms = data["n_atoms"]
        if not isinstance(n_atoms, int) or isinstance(n_atoms, bool) or n_atoms < 2:
            errors.append(f"[N_ATOMS] {rel}: invalid n_atoms={n_atoms!r}")

        for key in ("n_workers", "n_nodes"):
            v = data[key]
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                errors.append(f"[WORKERS] {rel}: invalid {key}={v!r}")

        for key in ("budget_limit", "runtime_s"):
            if not _is_finite_num(data[key]) or data[key] <= 0:
                errors.append(f"[TIMING] {rel}: invalid {key}={data[key]!r}")

        if not _is_finite_num(data["total_evaluations"]) or data["total_evaluations"] < 0:
            errors.append(f"[EVALS] {rel}: invalid total_evaluations={data['total_evaluations']!r}")

        if not _is_finite_num(data["final_energy"]) or not _is_finite_num(data["energy_per_atom"]):
            errors.append(f"[NAN/INF] {rel}: non-finite final_energy or energy_per_atom")
        elif isinstance(n_atoms, int) and n_atoms > 0:
            expected_epa = data["final_energy"] / n_atoms
            if not math.isclose(data["energy_per_atom"], expected_epa, rel_tol=1e-9, abs_tol=1e-12):
                errors.append(f"[ENERGY MATH] {rel}: energy_per_atom={data['energy_per_atom']} != {expected_epa}")

        if data["target_energy"] is not None:
            if not _is_finite_num(data["target_energy"]) or not _is_finite_num(data["energy_gap"]):
                errors.append(f"[NAN/INF] {rel}: non-finite target_energy or energy_gap")
            else:
                expected_gap = data["final_energy"] - data["target_energy"]
                if not math.isclose(data["energy_gap"], expected_gap, rel_tol=1e-9, abs_tol=1e-12):
                    errors.append(f"[GAP MATH] {rel}: energy_gap={data['energy_gap']} != {expected_gap}")
            if not isinstance(data["solved"], bool):
                errors.append(f"[SOLVED] {rel}: expected bool, got {data['solved']!r}")

        inertia = data["principal_inertia"]
        if not isinstance(inertia, list) or len(inertia) != 3 or not all(_is_finite_num(x) and x >= -1e-9 for x in inertia):
            errors.append(f"[INERTIA] {rel}: invalid principal_inertia={inertia!r}")
        elif inertia != sorted(inertia):
            errors.append(f"[INERTIA] {rel}: principal_inertia not sorted ascending: {inertia}")

        # History monotonicity & best-entry consistency
        history = data["history"]
        if not isinstance(history, list):
            errors.append(f"[HISTORY] {rel}: history is not a list")
        elif history:
            prev_t, prev_ev = -math.inf, -1
            for idx, entry in enumerate(history):
                if not isinstance(entry, dict) or not {"elapsed_s", "evals", "energy"}.issubset(entry.keys()):
                    errors.append(f"[HISTORY] {rel}: entry[{idx}] missing required keys")
                    break
                t_el, ev, en = entry["elapsed_s"], entry["evals"], entry["energy"]
                if not (_is_finite_num(t_el) and _is_finite_num(ev) and _is_finite_num(en)):
                    errors.append(f"[HISTORY NAN/INF] {rel}: entry[{idx}] has non-finite value {entry}")
                    break
                if t_el < prev_t - 1e-6:
                    errors.append(f"[HISTORY ORDER] {rel}: elapsed_s went backwards at entry[{idx}] ({t_el} < {prev_t})")
                if ev < prev_ev:
                    errors.append(f"[HISTORY ORDER] {rel}: evals went backwards at entry[{idx}] ({ev} < {prev_ev})")
                prev_t, prev_ev = t_el, ev

            best_entry = min(history, key=lambda item: item["energy"])
            if not math.isclose(data["time_to_best_s"], best_entry["elapsed_s"], rel_tol=1e-9, abs_tol=1e-9):
                errors.append(f"[HISTORY BEST] {rel}: time_to_best_s={data['time_to_best_s']} != {best_entry['elapsed_s']}")
            if data["evals_to_best"] != int(best_entry["evals"]):
                errors.append(f"[HISTORY BEST] {rel}: evals_to_best={data['evals_to_best']} != {best_entry['evals']}")

    print(f"\n=== BENCHMARKS DIAGNOSTIC REPORT ({total_files} file(s) scanned): {len(errors)} issue(s) found ===")
    for i, err in enumerate(errors, 1):
        print(f"{i:3d}. {err}")

if __name__ == "__main__":
    diagnose_records_database()
    diagnose_benchmarks_database()