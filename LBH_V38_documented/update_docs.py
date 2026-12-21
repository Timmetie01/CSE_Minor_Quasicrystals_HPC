"""Apply the documentation update to an existing V38 installation.

Run from the repository root. Preview with --preview. This tool skips missing
or locally changed modules and never touches JSON presets or experiment data.
It checks both the original release hash and the executable syntax tree
before backing up and replacing any file.
"""

import argparse
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

PACKAGE = Path("src/main_code/global_optimizers/basin_hopping_library")
HERE = Path(__file__).resolve().parent


def executable_tree(source):
    """Return Python syntax without source positions or leading docstrings.

    :param source: Python source bytes to parse and compile.
    :return: AST dump containing all executable statements and defaults.
    """
    compile(source, "<LBH module>", "exec")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if ast.get_docstring(node) is not None:
                node.body.pop(0)
    return ast.dump(tree)


def replace_file(dest, contents):
    """Replace dest using a sibling temporary file and preserve permission bits."""
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_bytes(contents)
        temp.chmod(dest.stat().st_mode & 0o777)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def main():
    """Plan a documentation-only update, save a backup and apply it.

    :raises SystemExit: For an incorrect project root or an unexpected
        executable difference between a release module and its replacement.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--preview", action="store_true", help="List changes without writing files")
    args = parser.parse_args()
    root = args.project.resolve()
    target = root / PACKAGE
    if not (target / "LBH.py").is_file() or target.resolve() == (HERE / PACKAGE).resolve():
        raise SystemExit(
            "Run from the root of your installed V38 repository, or use --project PATH."
        )
    manifest = json.loads((HERE / "original_hashes.json").read_text())
    plan = []
    for src in sorted((HERE / PACKAGE).rglob("*.py")):
        rel = src.relative_to(HERE / PACKAGE)
        dest = target / rel
        if not dest.is_file() or dest.is_symlink() or not dest.resolve().is_relative_to(root):
            print("SKIP missing or linked file", rel)
            continue
        old, new = dest.read_bytes(), src.read_bytes()
        if old == new:
            continue
        if hashlib.sha256(old).hexdigest() != manifest.get(rel.as_posix()):
            print("SKIP local differences", rel)
            continue
        if executable_tree(old) != executable_tree(new):
            raise SystemExit(f"Executable changes detected in {rel}. No files written.")
        plan.append((dest, old, new))
        print("DOCUMENT", rel)
    if args.preview or not plan:
        print("Planned updates", len(plan))
        return
    backup = root / ".lbh_backups" / datetime.now().strftime("docs_%Y%m%d_%H%M%S_%f")
    if not backup.resolve().is_relative_to(root):
        raise SystemExit("Backup location must be within the project.")
    backup.mkdir(parents=True, exist_ok=False)
    for dest, old, new in plan:
        saved = backup / dest.relative_to(root)
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, saved)
    print("Backup", backup)
    written = []
    try:
        for dest, old, new in plan:
            if dest.read_bytes() != old:
                raise RuntimeError(f"File changed during update: {dest}")
            replace_file(dest, new)
            written.append((dest, old))
    except BaseException:
        for dest, old in reversed(written):
            replace_file(dest, old)
        raise
    print("Documented modules", len(written))


if __name__ == "__main__":
    main()
