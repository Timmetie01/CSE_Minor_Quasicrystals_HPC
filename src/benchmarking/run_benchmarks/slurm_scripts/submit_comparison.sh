#!/bin/bash
set -euo pipefail

ACCOUNT="research-eemcs-diam"
SEEDS=40
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER="$SCRIPT_DIR/slurm_comparison_worker.sh"

mkdir -p logs

# Format: "POTENTIAL N_ATOMS BUDGET_S WALLTIME TARGET_ENERGY"
# (Use "-" for TARGET_ENERGY when no early stopping is desired)
CONFIGS=(
    "OP 25  60   01:00:00 -"
    "OP 50  120  02:00:00 -"
    "OP 100 300  04:30:00 -"
    "OP 150 600  08:00:00 -"
    "LJ 98  300  04:30:00 -543.665361"
    "LJ 100 300  04:30:00 -557.039820"
    "LJ 147 600  08:00:00 -876.461207"
)

METHODS=(lbh)

for cfg in "${CONFIGS[@]}"; do
    read -r POT N_ATOMS BUDGET_S WALLTIME TARGET <<< "$cfg"
    if [[ "$TARGET" == "-" ]]; then
        TARGET=""
    fi

    for METHOD in "${METHODS[@]}"; do
        RES_ARGS=(--ntasks=16 --cpus-per-task=1)
        if [[ "$METHOD" == "lbh" ]]; then
            RES_ARGS=(--ntasks=1 --cpus-per-task=16)
        fi

        JOB_NAME="cmp_${METHOD}_${POT}_${N_ATOMS}"
        echo "Submitting $JOB_NAME (budget=${BUDGET_S}s, walltime=${WALLTIME}, target=${TARGET:-none})"
        sbatch \
            --account="$ACCOUNT" \
            --mail-type=END,FAIL \
            --time="$WALLTIME" \
            --job-name="$JOB_NAME" \
            "${RES_ARGS[@]}" \
            "$WORKER" "$METHOD" "$POT" "$N_ATOMS" "$BUDGET_S" "$SEEDS" "$TARGET"
    done
done
