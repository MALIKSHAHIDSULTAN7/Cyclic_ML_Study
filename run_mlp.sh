#!/bin/bash
# Run the DNN (CPU only) for several seeds; each run appends one row to
# fft_dnn_results.csv (and one row per lambda to dnn_tuning.csv).
# The first seed also saves the test-set embeddings + PCA / t-SNE plots.

SCRIPT="./DL/mlp_fft.py"
DATA="extracted_fft_data.csv"
OUT="fft_dnn_results.csv"
TUNING_OUT="dnn_tuning.csv"
EMB_DIR="fft_dnn_embeddings"

TEST_SIZE=0.2          # same as the ML benchmark -> same test set per seed
VAL_SIZE=0.2           # fraction of the training part used for validation
AVERAGE="macro"        # macro | weighted | micro
LAMBDAS=(0.001 0.01 0.1 1.0)   # L2 kernel-regularization grid
LR=0.001               # fixed Adam learning rate
LEAKY_SLOPE=0.3
EPOCHS=200             # max epochs (early stopping on val loss)
BATCH_SIZE=64
PATIENCE=30
REFIT_FULL=false       # true -> retrain on train+val before testing

SEEDS=(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29)

# CPU only: hide all GPUs from TensorFlow
export CUDA_VISIBLE_DEVICES="-1"
export TF_CPP_MIN_LOG_LEVEL=2

mkdir -p logs_dnn

for SEED in "${SEEDS[@]}"; do
    echo "===== Running DNN seed ${SEED} ====="

    EXTRA=()
    if [ "${SEED}" == "${SEEDS[0]}" ]; then
        EXTRA+=(--save_embeddings)
    fi
    if [ "${REFIT_FULL}" == "true" ]; then
        EXTRA+=(--refit_full)
    fi

    python -u "${SCRIPT}" \
        --seed "${SEED}" \
        --data "${DATA}" \
        --out "${OUT}" \
        --tuning_out "${TUNING_OUT}" \
        --test_size "${TEST_SIZE}" \
        --val_size "${VAL_SIZE}" \
        --average "${AVERAGE}" \
        --lambdas "${LAMBDAS[@]}" \
        --lr "${LR}" \
        --leaky_slope "${LEAKY_SLOPE}" \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --patience "${PATIENCE}" \
        --emb_dir "${EMB_DIR}" \
        "${EXTRA[@]}" \
        2>&1 | tee "logs_dnn/seed_${SEED}.log"
done

echo "All seeds done. Results in ${OUT}"