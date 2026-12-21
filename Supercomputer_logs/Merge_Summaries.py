from pathlib import Path
import re
import sys

# Base directory is the folder containing this script (Supercomputer_logs)
base_dir = Path(__file__).resolve().parent

if len(sys.argv) > 1:
    folder_name = sys.argv[1].strip()
else:
    folder_name = input("Enter subfolder name inside Supercomputer_logs: ").strip()

target_dir = base_dir / folder_name

if not folder_name or not target_dir.is_dir():
    raise FileNotFoundError(f"Subfolder not found in {base_dir}: '{folder_name}'")

line_re = re.compile(r"^\s*N=\s*(\d+)\s*\|")
entries: dict[int, str] = {}

# Recursively scan all subsubfolders (regardless of naming scheme) for Summary_*.txt
for path in sorted(target_dir.rglob("Summary_*.txt")):
    if path.name.endswith("_COMBINED.txt"):
        continue
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\r\n")
            match = line_re.match(stripped)
            if match:
                n_val = int(match.group(1))
                entries[n_val] = stripped

sorted_ns = sorted(entries.keys())
n_min, n_max = (sorted_ns[0], sorted_ns[-1]) if sorted_ns else (0, 0)

header = (
    "=" * 70 + "\n"
    f"FINAL SUMMARY ACROSS CLUSTER SIZES N={n_min}-{n_max}\n"
    + "=" * 70
)

out_file = target_dir / f"Summary_{folder_name}_COMBINED.txt"

with out_file.open("w", encoding="utf-8") as out:
    out.write(header + "\n")
    for n_val in sorted_ns:
        out.write(entries[n_val] + "\n")

print(f"Wrote {len(sorted_ns)} entries to: {out_file}")