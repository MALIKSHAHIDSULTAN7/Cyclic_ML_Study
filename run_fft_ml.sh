#!/bin/bash
# Run all models for several seeds; each run appends rows to results.csv

DATA="extracted_fft_data.csv"
OUT="fft_ml_results.csv"
FOLDS=5
SEEDS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30)

mkdir -p logs

for SEED in "${SEEDS[@]}"; do
    echo "===== Running seed ${SEED} ====="
    python -u ./ML/ml_fft.py \
        --seed "${SEED}" \
        --data "${DATA}" \
        --out "${OUT}" \
        --folds "${FOLDS}" \
        2>&1 | tee "logs/seed_${SEED}.log"
done

echo "All seeds done. Results in ${OUT}"