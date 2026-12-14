# Cyclic_ML_Study

Identifying a person from an ECG recording, comparing three representations of the same signals:

- **Cyclic features**: 256 values per recording, the magnitude of `Ryxa`, indexed by lag (`Tau1`) from -546 to 474 in steps of 4
- **FFT features**: 6,000 frequency bins per recording, 0 to just under 100 Hz
- **Raw signal**: 12,000 samples per recording (60 s at 200 Hz)

The dataset has 993 recordings from 20 subjects (47 to 50 each). Every model is trained and tested on repeated random splits, one per seed.

## Results

Test-set mean ± standard deviation over 30 seeds (0-29), in percent. Precision, recall and F1 are macro-averaged.

| Input | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Cyclic | Random forest | 99.23 ± 0.57 | 99.30 ± 0.51 | 99.23 ± 0.57 | 99.21 ± 0.59 |
| Cyclic | LDA | 98.76 ± 0.72 | 98.91 ± 0.59 | 98.77 ± 0.72 | 98.73 ± 0.74 |
| Cyclic | XGBoost | 97.72 ± 0.87 | 97.93 ± 0.79 | 97.72 ± 0.87 | 97.70 ± 0.88 |
| Cyclic | SVM | 96.68 ± 0.86 | 96.97 ± 0.80 | 96.70 ± 0.86 | 96.65 ± 0.88 |
| Cyclic | MLP | 96.60 ± 1.32 | 96.97 ± 1.15 | 96.61 ± 1.31 | 96.58 ± 1.32 |
| Cyclic | KNN | 94.57 ± 1.39 | 95.15 ± 1.22 | 94.60 ± 1.39 | 94.53 ± 1.43 |
| FFT | LDA | 99.82 ± 0.34 | 99.84 ± 0.29 | 99.82 ± 0.33 | 99.82 ± 0.34 |
| FFT | SVM | 99.63 ± 0.53 | 99.68 ± 0.45 | 99.63 ± 0.52 | 99.63 ± 0.53 |
| FFT | MLP | 94.97 ± 2.46 | 95.81 ± 1.99 | 95.00 ± 2.45 | 94.95 ± 2.55 |
| FFT | XGBoost | 94.67 ± 1.51 | 95.22 ± 1.34 | 94.70 ± 1.51 | 94.66 ± 1.49 |
| FFT | Random forest | 94.14 ± 1.39 | 94.98 ± 1.19 | 94.17 ± 1.39 | 93.75 ± 1.57 |
| FFT | KNN | 62.98 ± 3.33 | 71.28 ± 3.22 | 63.17 ± 3.31 | 60.84 ± 3.71 |
| Raw | 1D-CNN | 99.98 ± 0.09 | 99.98 ± 0.08 | 99.98 ± 0.09 | 99.98 ± 0.09 |
| Raw | WaveNet-style CNN | 98.89 ± 0.73 | 99.02 ± 0.64 | 98.90 ± 0.72 | 98.87 ± 0.76 |

Splits are by recording, so each subject appears in both training and test sets. The scores measure recognition of known subjects, not generalization to new ones.

## Setup

The results were produced with Python 3.11 on Linux. The scripts use `fcntl`, so they do not run natively on Windows.

Two of the data files are stored with [Git LFS](https://git-lfs.com). Install it before cloning; otherwise those files arrive as small text pointers and the FFT and raw-signal scripts fail.

```bash
git lfs install
git clone https://github.com/MALIKSHAHIDSULTAN7/Cyclic_ML_Study.git
cd Cyclic_ML_Study
conda create -n ecg python=3.11
conda activate ecg
pip install -r requirements.txt
```

## Hardware

All results were produced on one Linux server:

| Component | Specification |
|---|---|
| CPU | 2 × Intel Xeon Gold 6130 (16 cores each, 32 cores total, 2.1 GHz base, 3.7 GHz max) |
| Memory | 125 GiB RAM |
| GPU | 2 × NVIDIA Tesla V100-PCIE, 32 GB each (driver 580.173.02) |

- **Classical classifiers** (RF, KNN, SVM, XGBoost, LDA): CPU only, using all cores.
- **MLP**: CPU only. The run scripts hide the GPUs.
- **1D-CNN and WaveNet**: one V100 (GPU 0), with PyTorch built for CUDA 12.6. They fall back to the CPU if no GPU is available, but run much more slowly.

## Data

All model inputs are included in the repository root:

| File | Used by | Shape | Storage |
|---|---|---|---|
| `CYC.csv` | Cyclic models | 993 × 258 | Git |
| `extracted_fft_data.csv` | FFT models | 993 × 6,002 | Git LFS (132 MB) |
| `extracted_signals.csv` | 1D-CNN, WaveNet | 993 × 12,002 | Git LFS (249 MB) |

If the LFS files were not downloaded, run `git lfs pull`.

Each row is one recording. Besides the features, there are two metadata columns: `subject` and `file` in `CYC.csv`, and `Subject` and `Recording` in the other two. The subject is the label; the file name is dropped before training.

### Rebuilding the inputs (optional)

- `python get_ryxa_data.py` extracts the cyclic features from the `.mat` files in `red/`.
- `python get_fft_ts_data.py` extracts the raw signals and their FFT amplitudes. It needs the original `ECG_timeseries` recordings, which are not included, and its hard-coded paths must be edited first.

Only recordings whose names start with `m` are used. Two with fewer than 12,000 samples are excluded (`short_records.csv`).

## Reproducing the results

**Move the existing result files away first.** The scripts append to them, so rerunning would duplicate rows, and `run_wavenet_cnn.sh` skips any seed that already has a result.

```bash
mkdir -p reference
mv *_results.csv reference/
```

Then run the experiments you need from the repository root:

| Command | Experiment | Output | Recorded fit time, 30 seeds |
|---|---|---|---|
| `bash run_cyc_ml.sh` | Cyclic, classical models | `cyc_ml_results.csv` | 1.8 h |
| `bash run_mlp_cyc.sh` | Cyclic, MLP | `cyc_dnn_results.csv` | 0.6 h |
| `bash run_fft_ml.sh` | FFT, classical models | `fft_ml_results.csv` | 75 h (68 h is XGBoost) |
| `bash run_mlp.sh` | FFT, MLP | `fft_dnn_results.csv` | 0.7 h |
| `bash run_wavenet_cnn.sh` | Raw signal, 1D-CNN and WaveNet | `cnn_raw_results.csv`, `wavenet_raw_results.csv` | 4.1 h |

Summarize whatever has finished:

```bash
python - <<'PY'
import glob
import pandas as pd

metrics = ["test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]
for path in sorted(glob.glob("*_results.csv")):
    df = pd.read_csv(path)
    print(f"\n{path}")
    print((df.groupby("model")[metrics].agg(["mean", "std"]) * 100).round(2).to_string())
PY
```

Seeds fix the splits and model initialization. Small differences are still possible across hardware and library versions.

### Running part of an experiment

```bash
# One seed, selected classical models (RF, KNN, SVM, XGB, LDA)
python ML/ml_cyc.py --seed 0 --models RF LDA --out my_results.csv

# One seed of the 1D-CNN, saving embeddings and PCA / t-SNE plots to emb/seed0/
python DL/nets.py --model cnn --seed 0 --out my_cnn.csv --tuning_out my_cnn_tuning.csv --save_embeddings

# WaveNet only, all seeds, on GPU 1
GPU=1 MODELS="wavenet" bash run_wavenet_cnn.sh
```

Every Python script lists its options with `--help`.

## Method

For each seed, 20% of recordings are held out for testing, stratified by subject.

- **Classical models** (`ML/`): features are standardized, and hyperparameters are chosen by 5-fold cross-validated grid search on the training set. The best configuration is refit on the whole training set.
- **MLP** (`DL/mlp_CYC.py`, `DL/mlp_fft.py`): three hidden layers (64, 32, 16) with batch normalization and leaky ReLU, in TensorFlow on the CPU. The L2 strength is tuned.
- **1D-CNN and WaveNet** (`DL/nets.py`): 64-filter convolutional networks with global average pooling, in PyTorch. L2 strength and dropout are tuned.

The neural networks hold out 20% of the training set for validation. It is used for early stopping and tuning, and the selected model is tested without refitting.

## Repository layout

```text
ML/                    Classical models
DL/                    MLP, 1D-CNN and WaveNet
run_*.sh               One script per experiment, looping over seeds
get_ryxa_data.py       Builds the cyclic features
get_fft_ts_data.py     Builds the raw-signal and FFT files
check_files.py         Compares the subjects and recordings in the three inputs
red/                   Source .mat files for the cyclic features
CYC.csv                Cyclic features
extracted_*.csv        FFT features and raw signals (Git LFS)
*_results.csv          Test metrics and chosen hyperparameters, one row per seed and model
test.py                Prints the shape and columns of extracted_signals.csv
```

The run scripts also create files that are not tracked here: logs (`logs/`, `logs_dnn/`), neural network validation scores (`*_tuning.csv`), and MLP embeddings, plots and saved models for seed 0 (`*_dnn_embeddings/`).
