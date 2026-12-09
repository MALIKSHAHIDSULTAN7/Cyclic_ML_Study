"""
Subject classification on RAW signals with a 1D-CNN or a WaveNet-inspired
dilated residual CNN (PyTorch).
"""

import argparse
import copy
import fcntl
import itertools
import json
import os
import random
import time
from datetime import datetime

# Needed for deterministic cuBLAS; must be set before CUDA is initialised
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, f1_score, log_loss,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

MODEL_LABELS = {"cnn": "1D-CNN", "wavenet": "WaveNet"}

# 1D-CNN blocks: (kernel size, average-pool by 2 after the block?)
CNN_BLOCKS = ((7, True), (5, True), (5, True), (3, False))


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, choices=["cnn", "wavenet"])
    p.add_argument("--seed", type=int, required=True, help="Random seed")
    p.add_argument("--data", type=str, default="extracted_signals.csv")
    p.add_argument("--out", type=str, default=None,
                   help="One row per seed with the final test metrics "
                        "(default: <model>_raw_results.csv)")
    p.add_argument("--tuning_out", type=str, default=None,
                   help="One row per (seed, lambda, dropout) with validation scores "
                        "(default: <model>_raw_tuning.csv)")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--val_size", type=float, default=0.2,
                   help="Fraction of the TRAINING part held out for validation")
    p.add_argument("--average", type=str, default="macro",
                   choices=["macro", "weighted", "micro"])
    p.add_argument("--lambdas", type=float, nargs="+", default=[1e-5, 1e-4],
                   help="L2 strengths on the conv kernels to tune "
                        "(penalty lambda * sum(w^2), as in Keras)")
    p.add_argument("--dropouts", type=float, nargs="+", default=[0.2,0.5],
                   help="Dropout rates to tune (default: fixed at 0.2)")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (fixed)")
    p.add_argument("--hidden", type=int, default=64, help="Number of conv filters")
    p.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 1, 2],
                   help="WaveNet dilation rates, one residual block per value")
    p.add_argument("--norm", type=str, default="global",
                   choices=["global", "per_signal", "none"],
                   help="global: one mean/std from the train part; "
                        "per_signal: z-score each signal on its own; none: raw")
    p.add_argument("--epochs", type=int, default=100, help="Max epochs")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--patience", type=int, default=20,
                   help="Early-stopping patience on validation loss")
    p.add_argument("--device", type=str, default=None,
                   help="cuda / cpu (default: cuda if available)")
    p.add_argument("--save_embeddings", action="store_true",
                   help="Save test-set embeddings and PCA / t-SNE plots")
    p.add_argument("--emb_dir", type=str, default='./emb',
                   help="default: <model>_raw_embeddings")
    args = p.parse_args()
    args.out = args.out or f"{args.model}_raw_results.csv"
    args.tuning_out = args.tuning_out or f"{args.model}_raw_tuning.csv"
    args.emb_dir = args.emb_dir or f"{args.model}_raw_embeddings"
    args.device = torch.device(args.device or
                               ("cuda" if torch.cuda.is_available() else "cpu"))
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Normalisation (statistics from the train part only)
# --------------------------------------------------------------------------
def fit_normaliser(X_tr, mode):
    if mode == "global":
        mu, sd = float(X_tr.mean()), float(X_tr.std())
        return lambda X: (X - mu) / (sd + 1e-8)
    if mode == "per_signal":   # uses no train statistics at all
        return lambda X: ((X - X.mean(axis=1, keepdims=True))
                          / (X.std(axis=1, keepdims=True) + 1e-8))
    return lambda X: X


def to_input(X, normalise, device):
    # (N, T) -> (N, 1, T): single-channel sequence, PyTorch Conv1d layout
    return torch.from_numpy(normalise(X).astype(np.float32)[:, None, :]).to(device)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class CNNClassifier(nn.Module):
    """Four conv blocks (kernels 7, 5, 5, 3; 64 filters each), BatchNorm + ReLU
    after every conv, AvgPool(2) after the first three, global average pooling,
    dropout, linear output layer."""

    def __init__(self, n_classes, hidden=64, dropout=0.2):
        super().__init__()
        blocks, in_ch = [], 1
        for k, pool in CNN_BLOCKS:
            blocks += [nn.Conv1d(in_ch, hidden, kernel_size=k, padding=k // 2),
                       nn.BatchNorm1d(hidden),
                       nn.ReLU()]
            if pool:
                blocks.append(nn.AvgPool1d(2))
            in_ch = hidden
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, n_classes)

    def embed(self, x):                       # (B, 1, T) -> (B, H)
        return self.features(x).mean(dim=-1)  # global average pooling

    def forward(self, x):
        return self.classifier(self.dropout(self.embed(x)))


class WaveNetResidualBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3,
                              padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(F.relu(self.conv(x)))


class WaveNetClassifier(nn.Module):
    """1x1 conv to 64 channels, then residual blocks of
    [dilated conv (k=3) -> ReLU -> dropout] + identity, global average pooling,
    linear output layer."""

    def __init__(self, n_classes, hidden=64, dropout=0.2, dilations=(1, 2, 1, 2)):
        super().__init__()
        self.input_proj = nn.Conv1d(1, hidden, kernel_size=1)
        self.blocks = nn.Sequential(*[WaveNetResidualBlock(hidden, d, dropout)
                                      for d in dilations])
        self.classifier = nn.Linear(hidden, n_classes)

    def embed(self, x):
        return self.blocks(self.input_proj(x)).mean(dim=-1)

    def forward(self, x):
        return self.classifier(self.embed(x))


def receptive_field(args):
    """Receptive field (in samples) of one output position before pooling."""
    if args.model == "wavenet":
        return 1 + sum(2 * d for d in args.dilations)
    rf, jump = 1, 1
    for k, pool in CNN_BLOCKS:
        rf += (k - 1) * jump
        if pool:
            rf += jump
            jump *= 2
    return rf


def fresh_model(seed, n_classes, dropout, args):
    set_seed(seed)   # same init for every configuration
    if args.model == "cnn":
        model = CNNClassifier(n_classes, args.hidden, dropout)
    else:
        model = WaveNetClassifier(n_classes, args.hidden, dropout, args.dilations)
    return model.to(args.device)


def l2_penalty(model, lam):
    """lambda * sum(w^2) over conv kernels (no biases, BatchNorm or output layer),
    the same as Keras kernel_regularizer=l2(lambda) on the conv layers."""
    return lam * sum((m.weight ** 2).sum()
                     for m in model.modules() if isinstance(m, nn.Conv1d))


@torch.no_grad()
def predict_proba(model, X, batch_size):
    model.eval()
    out = [F.softmax(model(X[i:i + batch_size]), dim=1)
           for i in range(0, len(X), batch_size)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def embed(model, X, batch_size):
    model.eval()
    return torch.cat([model.embed(X[i:i + batch_size])
                      for i in range(0, len(X), batch_size)]).cpu().numpy()


def train_with_validation(seed, lam, dropout, X_tr, y_tr, X_val, y_val,
                          n_classes, args):
    """Train on (X_tr, y_tr). Early stopping on validation loss; the weights of
    the epoch with the highest validation accuracy (ties broken by lower
    validation loss) are restored at the end, whether or not early stopping
    fired."""
    model = fresh_model(seed, n_classes, dropout, args)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    y_tr_t = torch.as_tensor(y_tr, device=args.device)
    gen = torch.Generator().manual_seed(seed)

    best_acc, best_loss, best_epoch, best_state = -np.inf, np.inf, 0, None
    es_best, es_wait = np.inf, 0
    epochs_run = 0

    for epoch in range(args.epochs):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(len(X_tr), generator=gen).to(args.device)
        run_loss, n_seen = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(X_tr[idx]), y_tr_t[idx]) + l2_penalty(model, lam)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(idx)
            n_seen += len(idx)
        epochs_run = epoch + 1

        proba = predict_proba(model, X_val, args.batch_size)
        with torch.no_grad():
            pen = float(l2_penalty(model, lam))
        # val_loss includes the L2 term (as Keras reports it)
        val_loss = log_loss(y_val, proba, labels=np.arange(n_classes)) + pen
        val_acc = accuracy_score(y_val, proba.argmax(1))
        print(f"    Epoch {epoch + 1:03d}/{args.epochs}  loss={run_loss / n_seen:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"({time.time() - t_ep:.1f}s)", flush=True)

        # Keep the best-val-accuracy epoch
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        # Early stopping on val_loss
        if val_loss < es_best:
            es_best, es_wait = val_loss, 0
        else:
            es_wait += 1
            if es_wait >= args.patience:
                print(f"    Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)

    # Scores of the restored (kept) weights
    proba = predict_proba(model, X_val, args.batch_size)
    val_acc = accuracy_score(y_val, proba.argmax(1))
    # Plain cross-entropy (without the L2 term), comparable across lambdas
    val_ce = log_loss(y_val, proba, labels=np.arange(n_classes))
    return model, {
        "val_accuracy": val_acc,
        "val_cross_entropy": val_ce,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
    }


# --------------------------------------------------------------------------
# Embeddings: save + PCA / t-SNE plots
# --------------------------------------------------------------------------
def save_and_plot_embeddings(model, X_test_in, y_test, y_pred, class_names,
                             seed, out_dir, model_label, batch_size):
    os.makedirs(out_dir, exist_ok=True)

    emb = embed(model, X_test_in, batch_size)

    np.save(os.path.join(out_dir, f"test_embeddings_seed{seed}.npy"), emb)
    emb_df = pd.DataFrame(emb, columns=[f"emb_{i}" for i in range(emb.shape[1])])
    emb_df.insert(0, "predicted", class_names[y_pred])
    emb_df.insert(0, "subject", class_names[y_test])
    emb_df.to_csv(os.path.join(out_dir, f"test_embeddings_seed{seed}.csv"),
                  index=False)

    pca = PCA(n_components=2, random_state=seed)
    emb_pca = pca.fit_transform(emb)
    var = pca.explained_variance_ratio_ * 100

    n = emb.shape[0]
    perplexity = float(min(30, max(5, (n - 1) // 3)))
    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca",
                learning_rate="auto", random_state=seed)
    emb_tsne = tsne.fit_transform(emb)

    pd.DataFrame({
        "subject": class_names[y_test],
        "predicted": class_names[y_pred],
        "pca_1": emb_pca[:, 0], "pca_2": emb_pca[:, 1],
        "tsne_1": emb_tsne[:, 0], "tsne_2": emb_tsne[:, 1],
    }).to_csv(os.path.join(out_dir, f"test_projections_seed{seed}.csv"),
              index=False)

    n_cls = len(class_names)
    cmap = plt.get_cmap("tab20" if n_cls <= 20 else "gist_ncar")
    colors = [cmap(i / max(n_cls - 1, 1)) if n_cls > 20 else cmap(i)
              for i in range(n_cls)]
    wrong = y_pred != y_test

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    panels = [
        (axes[0], emb_pca, "PCA",
         f"PC1 ({var[0]:.1f}% var.)", f"PC2 ({var[1]:.1f}% var.)"),
        (axes[1], emb_tsne, f"t-SNE (perplexity={perplexity:g})",
         "t-SNE 1", "t-SNE 2"),
    ]
    for ax, Z, title, xl, yl in panels:
        for c in range(n_cls):
            m = y_test == c
            ax.scatter(Z[m & ~wrong, 0], Z[m & ~wrong, 1], s=22,
                       color=colors[c], alpha=0.85, linewidths=0,
                       label=str(class_names[c]))
            ax.scatter(Z[m & wrong, 0], Z[m & wrong, 1], s=34,
                       color=colors[c], marker="X",
                       edgecolors="black", linewidths=0.6)
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="X", ls="", color="grey",
                              markeredgecolor="black", markersize=7))
    labels.append("misclassified")
    fig.legend(handles, labels, title="Subject", loc="center left",
               bbox_to_anchor=(1.0, 0.5), frameon=False,
               ncol=1 if n_cls <= 20 else 2, fontsize=8)
    fig.suptitle(f"{model_label} embeddings (global average pooling, "
                 f"{emb.shape[1]}-d) - test set, seed {seed}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"test_embeddings_pca_tsne_seed{seed}.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    torch.save(model.state_dict(), os.path.join(out_dir, f"{model_label}_seed{seed}.pt"))
    print(f"  Embeddings, projections and plots saved to {out_dir}/")


# --------------------------------------------------------------------------
# I/O helpers (same as the ML / DNN benchmark)
# --------------------------------------------------------------------------
def append_row(path, row):
    df = pd.DataFrame([row])
    with open(path, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, os.SEEK_END)
        write_header = f.tell() == 0
        df.to_csv(f, header=write_header, index=False)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    seed = args.seed
    label = MODEL_LABELS[args.model]
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    data = pd.read_csv(args.data)
    # "Recording" is dropped here and never used again
    X = data.drop(columns=["Subject", "Recording"]).to_numpy(dtype=np.float32)
    le = LabelEncoder()
    Y = le.fit_transform(data["Subject"])
    class_names = le.classes_
    n_classes = len(class_names)
    T = X.shape[1]
    del data
    print(f"[seed={seed}] {label} on {args.device} | signals: {X.shape} (T={T}), "
          f"classes: {n_classes}, receptive field: {receptive_field(args)} samples")

    # 1) Same train/test split as the ML / DNN benchmark
    X_trainfull, X_test, Y_trainfull, Y_test = train_test_split(
        X, Y, test_size=args.test_size, random_state=seed, stratify=Y
    )
    # 2) Train / validation split of the training part
    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_trainfull, Y_trainfull, test_size=args.val_size,
        random_state=seed, stratify=Y_trainfull
    )
    print(f"[seed={seed}] train={len(Y_tr)}  val={len(Y_val)}  test={len(Y_test)}")

    # 3) Normalise with statistics of the train part only
    normalise = fit_normaliser(X_tr, args.norm)
    X_tr_in = to_input(X_tr, normalise, args.device)
    X_val_in = to_input(X_val, normalise, args.device)
    X_test_in = to_input(X_test, normalise, args.device)

    # 4) Tune (lambda, dropout) on validation
    t0 = time.time()
    best = None
    for lam, dr in itertools.product(args.lambdas, args.dropouts):
        print(f"  --- lambda={lam:g}, dropout={dr:g}")
        model, r = train_with_validation(seed, lam, dr, X_tr_in, Y_tr,
                                         X_val_in, Y_val, n_classes, args)
        print(f"  lambda={lam:<8g} dropout={dr:<4g} "
              f"val_acc={r['val_accuracy']:.4f}  "
              f"val_CE={r['val_cross_entropy']:.4f}  "
              f"best_epoch={r['best_epoch']}/{r['epochs_run']}")
        append_row(args.tuning_out, {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "seed": seed, "model": label, "lambda": lam, "dropout": dr,
            "val_accuracy": round(r["val_accuracy"], 6),
            "val_cross_entropy": round(r["val_cross_entropy"], 6),
            "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
        })
        # Highest val accuracy; ties broken by lower val cross-entropy
        key = (r["val_accuracy"], -r["val_cross_entropy"])
        if best is None or key > best[0]:
            best = (key, lam, dr, r, model)
    fit_time = time.time() - t0

    _, best_lam, best_dr, best_r, best_model = best
    print(f"  Best: lambda={best_lam:g}, dropout={best_dr:g}  "
          f"(val_acc={best_r['val_accuracy']:.4f})")

    # 5) Evaluate the selected model (trained on train, chosen on val; no refit)
    #    on the untouched test set
    Y_pred = predict_proba(best_model, X_test_in, args.batch_size).argmax(1)

    acc = accuracy_score(Y_test, Y_pred)
    prec = precision_score(Y_test, Y_pred, average=args.average, zero_division=0)
    rec = recall_score(Y_test, Y_pred, average=args.average, zero_division=0)
    f1 = f1_score(Y_test, Y_pred, average=args.average, zero_division=0)
    print(f"  Test  acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  f1={f1:.4f}")
    print(f"  Time: {fit_time:.1f}s")

    best_params = {"lambda": best_lam, "dropout": best_dr, "lr": args.lr,
                   "batch_size": args.batch_size, "hidden": args.hidden,
                   "norm": args.norm}
    if args.model == "wavenet":
        best_params["dilations"] = args.dilations

    append_row(args.out, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "model": label,
        "val_size": args.val_size,
        "val_accuracy": round(best_r["val_accuracy"], 6),
        "val_cross_entropy": round(best_r["val_cross_entropy"], 6),
        "best_epoch": best_r["best_epoch"],
        "epochs_run": best_r["epochs_run"],
        "test_accuracy": round(acc, 6),
        f"test_precision_{args.average}": round(prec, 6),
        f"test_recall_{args.average}": round(rec, 6),
        f"test_f1_{args.average}": round(f1, 6),
        "fit_time_sec": round(fit_time, 2),
        "best_params": json.dumps(best_params),
    })

    # 6) Embeddings before the classification layer (test set)
    if args.save_embeddings:
        save_and_plot_embeddings(best_model, X_test_in, Y_test, Y_pred,
                                 class_names, seed,
                                 os.path.join(args.emb_dir, f"seed{seed}"),
                                 label, args.batch_size)

    print(f"\n[seed={seed}] Results appended to {args.out} "
          f"(per-configuration scores in {args.tuning_out})")


if __name__ == "__main__":
    main()