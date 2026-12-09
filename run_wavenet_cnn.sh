#!/usr/bin/env bash
# Run the 1D-CNN and WaveNet on the raw signals for seeds 0-29.
#
# Usage:
#   bash run_raw_models.sh                 # both models, seeds 0-29
#   GPU=1 bash run_raw_models.sh           # use GPU 1
#   MODELS="wavenet" bash run_raw_models.sh
#
# Seeds already present in <model>_raw_results.csv are skipped, so the
# script can be restarted after an interruption without duplicating rows.
# One log file per (model, seed) goes to logs/.

set -u

SCRIPT="./DL/nets.py"
DATA="extracted_signals.csv"
MODELS="${MODELS:-cnn wavenet}"
SEEDS=$(seq 0 29)
GPU="${GPU:-0}"
LOG_DIR="logs"

# Extra options per model (e.g. WAVENET_ARGS="--dilations 1 2 4 8")
CNN_ARGS="${CNN_ARGS:-}"
WAVENET_ARGS="${WAVENET_ARGS:-}"

export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$LOG_DIR"
failed=()

for model in $MODELS; do
    case "$model" in
        cnn)     label="1D-CNN";  extra="$CNN_ARGS" ;;
        wavenet) label="WaveNet"; extra="$WAVENET_ARGS" ;;
        *) echo "Unknown model: $model"; exit 1 ;;
    esac
    results="${model}_raw_results.csv"

    for seed in $SEEDS; do
        # Skip seeds that already have a result row (columns: timestamp,seed,model,...)
        if [[ -f "$results" ]] && grep -q "^[^,]*,${seed},${label}," "$results"; then
            echo "[$(date '+%F %T')] $label seed $seed: already done, skipping"
            continue
        fi

        log="$LOG_DIR/${model}_seed${seed}.log"
        echo "[$(date '+%F %T')] $label seed $seed: running (log: $log)"
        # shellcheck disable=SC2086
        if python -u "$SCRIPT" --model "$model" --seed "$seed" --data "$DATA" $extra \
                > "$log" 2>&1; then
            grep "Test  acc" "$log" | sed "s/^/    /"
        else
            echo "    FAILED (see $log)"
            failed+=("$model:$seed")
        fi
    done
done

echo
if [[ ${#failed[@]} -eq 0 ]]; then
    echo "All runs finished."
else
    echo "Failed runs: ${failed[*]}"
    echo "Re-run this script to retry them (finished seeds are skipped)."
fi