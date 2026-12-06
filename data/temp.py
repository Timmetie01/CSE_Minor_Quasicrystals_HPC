import numpy as np
from data.data_handling import RECORDS_DIR, get_potential_func, cluster_potential

def fix_conflicted_by_n_matching_npy():
    conflict_prefixes = ("<<<<<<<", "=======", ">>>>>>>", "|||||||")
    pot_func = get_potential_func("OP", (7.5, 0.59))

    targets = [
        (
            RECORDS_DIR / "OP" / "7.5_0.59" / "overall_by_N.log",
            RECORDS_DIR / "OP" / "7.5_0.59" / "overall",
        ),
        (
            RECORDS_DIR / "OP" / "7.5_0.59" / "methods" / "gen_alg_parallelized_by_N.log",
            RECORDS_DIR / "OP" / "7.5_0.59" / "methods" / "gen_alg_parallelized",
        ),
    ]

    for log_file, npy_dir in targets:
        raw_text = log_file.read_text(encoding="utf-8")

        # Gather all candidate lines per N from both sides of the conflict
        candidates_by_n = {}
        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(conflict_prefixes):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 8:
                continue
            n_atoms = int(parts[1].split("=", 1)[1].strip())
            energy = float(parts[3].split("=", 1)[1].strip())
            candidates_by_n.setdefault(n_atoms, []).append((energy, raw_line.rstrip("\r\n")))

        max_n = max(candidates_by_n.keys())
        out_lines = []

        for n in range(1, max_n + 1):
            cands = candidates_by_n.get(n, [])
            if not cands:
                out_lines.append("")
                continue

            npy_path = npy_dir / f"{n}.npy"
            actual_e = float(cluster_potential(np.load(npy_path), pot_func))

            # Pick the candidate line whose logged energy matches actual_e
            best_e, best_line = min(cands, key=lambda item: abs(item[0] - actual_e))
            if abs(best_e - actual_e) > 1e-9:
                # Replace the E = ... column in-place while preserving all other columns
                raw_parts = best_line.split("|")
                raw_parts[3] = f" E = {actual_e:18.10f} "
                best_line = "|".join(raw_parts)

            out_lines.append(best_line)

        log_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"Synced {log_file} to .npy files on disk")

if __name__ == "__main__":
    fix_conflicted_by_n_matching_npy()