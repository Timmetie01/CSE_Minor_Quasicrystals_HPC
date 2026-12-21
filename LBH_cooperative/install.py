"""Install the cooperative extension into an existing V38 checkout.

From the repo root, use python LBH_cooperative/install.py --preview to inspect
the plan. Omit --preview to back up affected sources and install the patch.
No Python project modules are imported and no simulation is started.
"""

import argparse
import ast
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import tempfile

HERE = Path(__file__).resolve().parent
B = Path("src/main_code/global_optimizers/basin_hopping_library")
MARKER = b"# --- Cooperative LBH ---"
ORIGINALS = {
    "be53198cc401ef77f1903d28028f714fde31036462f06b01aef195777e37a3f0",
    "74b059491e7b792b945de08c275a3aec63c9e0e4d62d006386d86355af89e8ba",
}
FILES = (
    B / "config.py",
    B / "LBH.py",
    B / "base_camp.py",
    B / "parallel_cooperative_LBH.py",
    B / "lbh/check_cooperation.py",
    Path("sandbox_parallel.py"),
)


def merged_config(old, source):
    """Append just the cooperation class, preserving the local V38 configuration."""
    names = {
        node.name
        for node in ast.parse(old).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    required = {
        "BenchmarkConfig",
        "LBHConfig",
        "ProblemConfig",
        "_validate_positive_real",
        "_validate_finite_real",
    }
    if not required <= names:
        raise SystemExit("Install the V38 config classes before applying this patch.")
    block = MARKER + source.split(MARKER, 1)[1]
    if MARKER in old or "CooperationConfig" in names:
        if block.strip() in old:
            return old
        raise SystemExit("Local CooperationConfig differs. No files written.")
    return old + b"\n\n" + block


def plan(root):
    """Validate all files before modifying anything. Refuse conflicts and symlinks."""
    if root == HERE or not (root / "src/main_code/classes.py").is_file():
        raise SystemExit("Run from the root of your installed V38 repository.")
    for name in (
        "LBH.py",
        "config.py",
        "parallel_LBH.py",
        "lbh/settings.py",
        "lbh/layers.py",
        "lbh/patience.py",
        "lbh/initialization.py",
        "lbh/perturbations.py",
    ):
        if not (root / B / name).is_file():
            raise SystemExit(f"Missing V38 dependency {name}. No files written.")
    if "def _serialise_problem(" not in (root / B / "parallel_LBH.py").read_text():
        raise SystemExit(
            "The installed parallel_LBH.py lacks the V38 problem serializer."
        )
    changes = []
    for rel in FILES:
        path = root / rel
        if (
            path.is_symlink()
            or path.resolve() != path
            or (path.exists() and not path.is_file())
        ):
            raise SystemExit(f"Unsafe destination {rel}. No files written.")
        old = path.read_bytes() if path.exists() else None
        new = (HERE / rel).read_bytes()
        if path.name == "config.py":
            new = merged_config(old, new)
        if old == new:
            continue
        if old is not None and path.name != "config.py":
            if (
                path.name != "LBH.py"
                or hashlib.sha256(old.replace(b"\r\n", b"\n")).hexdigest()
                not in ORIGINALS
            ):
                raise SystemExit(
                    f"Local changes to {rel}. No files written. Compare against {HERE / rel}."
                )
        compile(new, str(path), "exec")
        changes.append((path, old, new))
    return changes


def write_file(path, data):
    """Publish a complete file in a single rename, preserving existing permissions."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(data)
        temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    """Back up replacements, list additions and roll back on a failed write."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    root = args.project.resolve()
    changes = plan(root)
    if not changes:
        print("Already installed.")
        return
    for path, old, _ in changes:
        print("ADD" if old is None else "UPDATE", path.relative_to(root))
    if args.preview:
        return
    backup = (
        root / ".lbh_backups" / datetime.now().strftime("cooperative_%Y%m%d_%H%M%S_%f")
    )
    if backup.resolve() != backup:
        raise SystemExit("Refusing to follow a linked backup directory.")
    backup.mkdir(parents=True, exist_ok=False)
    added = []
    for path, old, _ in changes:
        if old is None:
            added.append(str(path.relative_to(root)))
        else:
            saved = backup / path.relative_to(root)
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved)
    (backup / "added.txt").write_text("".join(name + "\n" for name in added))
    print("Backup", backup)
    written = []
    try:
        for path, old, new in changes:
            if (
                path.resolve() != path
                or (path.read_bytes() if path.exists() else None) != old
            ):
                raise RuntimeError(f"Destination changed during installation {path}")
            write_file(path, new)
            written.append((path, old))
    except BaseException:
        for path, old in reversed(written):
            if old is None:
                path.unlink(missing_ok=True)
            else:
                write_file(path, old)
        raise
    print("Installed. Check with python sandbox_parallel.py --dry-run")


if __name__ == "__main__":
    main()
