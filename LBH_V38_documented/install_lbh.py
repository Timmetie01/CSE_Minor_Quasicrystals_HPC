"""Install the bundled LBH sources into an existing project.

Use --preview for a read-only plan. Use --project PATH to select a repository
other than the working directory. This installer replaces changed package
files, including the experiment script. For an existing V38 installation,
use update_docs.py to apply only matching documentation updates.
"""

import argparse
import ast
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import tempfile

PACKAGE = Path("src/main_code/global_optimizers/basin_hopping_library")
SOURCE = Path(__file__).resolve().parent / PACKAGE
MARKER = b"# --- Layered basin hopping (V38) ---"
BASE = "5677ca332140bfd212b343a336e97c4a92a697d819e688828bcd42bd0bc587ec"


def merge_config(original, packaged):
    """Choose how to integrate the layered dataclasses into the shared configuration.

    :param original: Existing config.py bytes, or None if absent.
    :param packaged: Complete configuration module shipped with this installer.
    :return: Packaged source for a clean baseline, existing source when the marker
        is present, or a copy with the layered definitions appended.
    :raises SystemExit: If class names conflict or required validators are missing.
    """
    # Preserve other local additions to the shared configuration module.
    if original is None or hashlib.sha256(original).hexdigest() == BASE:
        return packaged
    if MARKER in original:
        return original  # Preserve local edits on repeat installation.
    defined = {
        n.name for n in ast.parse(original).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    }
    if defined & {"LBHConfig", "LayerConfig", "BenchmarkConfig"}:
        raise SystemExit(
            "Local config already defines LBH classes. Merge the packaged config.py manually."
        )
    required = {
        "ProblemConfig",
        "_validate_positive_integer",
        "_validate_positive_real",
        "_validate_finite_real",
    }
    if not required <= defined:
        raise SystemExit(
            "Local config.py differs from the V38 repository. Compare it with the packaged config.py first."
        )
    return original.rstrip() + b"\n\n\n" + MARKER + packaged.split(MARKER, 1)[1]


def main():
    """Plan changes, back up affected files and apply replacements one at a time.

    The installer compiles Python sources before writing. A timestamped backup
    holds the previous copies and added.txt lists new paths. If a replacement
    raises an exception, the installer attempts to undo completed writes in
    reverse order. The preview exits before creating a backup or writing files.
    :raises SystemExit: If the destination lacks the expected project structure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    root = args.project.resolve()
    target = root / PACKAGE
    if (
        not (target / "feature_extraction.py").is_file()
        or not (root / "src/main_code/classes.py").is_file()
    ):
        raise SystemExit(
            "Run this from the CSE_Minor_Quasicrystals_HPC project root or use --project PATH."
        )
    if SOURCE.resolve() == target.resolve():
        raise SystemExit("Extract the installer outside the repository source tree.")
    changes = []
    for src in sorted(SOURCE.rglob("*")):
        if not src.is_file() or src.suffix not in {".py", ".json"} or "__pycache__" in src.parts:
            continue
        rel = src.relative_to(SOURCE)
        dest = target / rel
        if dest.is_symlink() or not dest.resolve().is_relative_to(root):
            raise SystemExit(f"Refusing a linked destination outside the project {dest}")
        old = dest.read_bytes() if dest.exists() else None
        new = src.read_bytes()
        if rel == Path("config.py"):
            new = merge_config(old, new)
        if rel == Path("lbh/__init__.py") and old is not None:
            continue
        if new == old:
            continue
        if src.suffix == ".py":
            compile(new, str(dest), "exec")
        changes.append((dest, old, new))
        print("ADD" if old is None else "UPDATE", rel)
    if not changes:
        print("No files to update.")
        return
    if args.preview:
        return
    backup = root / ".lbh_backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True, exist_ok=False)
    for dest, old, _ in changes:
        if old is not None:
            saved = backup / dest.relative_to(root)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, saved)
    (backup / "added.txt").write_text(
        "".join(str(p.relative_to(root)) + "\n" for p, o, _ in changes if o is None)
    )
    print("Backup", backup)
    applied = []
    try:
        for dest, old, new in changes:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
                tmp.write(new)
            path = Path(tmp.name)
            try:
                path.chmod((dest.stat().st_mode & 0o777) if old is not None else 0o644)
                path.replace(dest)
                applied.append((dest, old))
            finally:
                path.unlink(missing_ok=True)
    except BaseException:
        for dest, old in reversed(applied):
            if old is None:
                dest.unlink(missing_ok=True)
            else:
                shutil.copy2(backup / dest.relative_to(root), dest)
        raise
    print("Installed. Edit experiment() in", target / "lbh/benchmark.py")
    print(
        "Check with python -m src.main_code.global_optimizers.basin_hopping_library.lbh.check_config"
    )


if __name__ == "__main__":
    main()
