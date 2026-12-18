from datetime import datetime
from pathlib import Path
import re
import shutil
import sys
import numpy as np
from data.data_handling import cluster_potential, get_potential_func


def get_potential_from_path(target_path: str):
    """Infers potential type and parameters using data_handling.get_potential_func (includes OP taper)."""
    parts = Path(target_path).parts
    for i, part in enumerate(parts):
        if part.upper() in ("LJ", "OP") and i + 1 < len(parts):
            params = tuple(float(x) for x in parts[i + 1].split("_"))
            return get_potential_func(part.upper(), params)
    raise ValueError(f"Could not parse potential/parameters from path: {target_path}")


def merge_npy(ours_path: str, theirs_path: str, target_path: str):
    """Choose the .npy array with the lowest potential energy and store at ours_path."""
    pot_func = get_potential_from_path(target_path)
    e_ours = float(cluster_potential(np.load(ours_path), pot_func))
    e_theirs = float(cluster_potential(np.load(theirs_path), pot_func))

    if e_theirs < e_ours:
        shutil.copyfile(theirs_path, ours_path)


def extract_energy(line: str) -> float:
    match = re.search(r"\bE\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", line)
    return float(match.group(1)) if match else float("inf")


def merge_by_n_log(ours_path: str, theirs_path: str):
    """Keep the line with the lowest reported energy for each cluster size N."""
    ours_lines = Path(ours_path).read_text(encoding="utf-8").splitlines()
    theirs_lines = Path(theirs_path).read_text(encoding="utf-8").splitlines()

    merged = []
    for i in range(max(len(ours_lines), len(theirs_lines))):
        l_ours = ours_lines[i] if i < len(ours_lines) else ""
        l_theirs = theirs_lines[i] if i < len(theirs_lines) else ""

        if not l_ours.strip():
            merged.append(l_theirs)
        elif not l_theirs.strip():
            merged.append(l_ours)
        else:
            merged.append(l_theirs if extract_energy(l_theirs) < extract_energy(l_ours) else l_ours)

    Path(ours_path).write_text("\n".join(merged) + ("\n" if merged else ""), encoding="utf-8")


def extract_timestamp(line: str) -> datetime:
    match = re.search(r"(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})", line)
    if match:
        return datetime.fromisoformat(match.group(1).replace(" ", "T"))
    return datetime.max


def merge_chronological_log(ours_path: str, theirs_path: str):
    """Deduplicate and sort chronological log lines without invoking Git's line-diff engine."""
    ours_lines = Path(ours_path).read_text(encoding="utf-8").splitlines()
    theirs_lines = Path(theirs_path).read_text(encoding="utf-8").splitlines()

    seen = set()
    unique_lines = []
    for line in ours_lines + theirs_lines:
        stripped = line.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            unique_lines.append(line)

    unique_lines.sort(key=extract_timestamp)
    Path(ours_path).write_text(
        "\n".join(unique_lines) + ("\n" if unique_lines else ""), encoding="utf-8"
    )


if __name__ == "__main__":
    mode, _, ours_file, theirs_file, repo_path = sys.argv[1:6]
    if mode == "npy":
        merge_npy(ours_file, theirs_file, repo_path)
    elif mode == "by_n":
        merge_by_n_log(ours_file, theirs_file)
    elif mode == "log":
        merge_chronological_log(ours_file, theirs_file)