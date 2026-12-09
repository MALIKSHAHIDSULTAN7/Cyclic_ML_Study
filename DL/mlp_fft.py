"""
Subject classification on FFT features with a DNN.

"""

import argparse
import fcntl
import json
import os
import time
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, f1_score, log_loss,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

HIDDEN_UNITS = (64, 32, 16)


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, help="Random seed")
    p.add_argument("--data", type=str, default="extracted_fft_data.csv")
    p.add_argument("--out", type=str, default="fft_dnn_results.csv",
                   help="One row per seed with the final test metrics")
    p.add_argument("--tuning_out", type=str, default="dnn_tuning.csv",
                   help="One row per (seed, lambda) with validation scores")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--val_size", type=float, default=0.2,
                   help="Fraction of the TRAINING part held out for validation")
    p.add_argument("--average", type=str, default="macro",
                   choices=["macro", "weighted", "micro"])
    p.add_argument("--lambdas", type=float, nargs="+",
                   default=[1e-3, 1e-2, 1e-1, 1.0],
                   help="L2 kernel-regularization strengths to tune")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate (fixed)")
    p.add_argument("--leaky_slope", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=200, help="Max epochs")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--patience", type=int, default=30,
                   help="Early-stopping patience on validation loss")
    p.add_argument("--refit_full", action="store_true",
                   help="After tuning, retrain on train+val with the best lambda "
                        "for the best number of epochs (like refit=True in the ML code)")
    p.add_argument("--save_embeddings", action="store_true",
                   help="Save test-set embeddings and PCA / t-SNE plots")
    p.add_argument("--emb_dir", type=str, default="fft_dnn_embeddings")
    return p.parse_args()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def leaky_relu(slope, name):
    try:
        return layers.LeakyReLU(negative_slope=slope, name=name)   # Keras 3
    except TypeError:
        return layers.LeakyReLU(alpha=slope, name=name)            # Keras 2


def build_dnn(n_features, n_classes, lam, lr, slope):
    inputs = keras.Input(shape=(n_features,), name="input")
    x = inputs
    for i, units in enumerate(HIDDEN_UNITS, start=1):
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(lam),
                         name=f"dense_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = leaky_relu(slope, name=f"leaky_relu_{i}")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs, name="dnn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def embedding_layer_name():
    return f"leaky_relu_{len(HIDDEN_UNITS)}"


class KeepBestWeights(keras.callbacks.Callback):
    """Keep the weights of the epoch with the highest val_accuracy
    (ties broken by lower val_loss) and restore them at the end of training,
    whether or not early stopping fired."""

    def __init__(self):
        super().__init__()
        self.best_acc = -np.inf
        self.best_loss = np.inf
        self.best_epoch = 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        acc, loss = logs.get("val_accuracy"), logs.get("val_loss")
        if acc is None or loss is None:
            return
        if acc > self.best_acc or (acc == self.best_acc and loss < self.best_loss):
            self.best_acc, self.best_loss = acc, loss
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def fresh_model(seed, n_features, n_classes, lam, args):
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)   # same init for every lambda
    return build_dnn(n_features, n_classes, lam, args.lr, args.leaky_slope)


def train_with_validation(seed, lam, X_tr, y_tr, X_val, y_val, n_classes, args):
    model = fresh_model(seed, X_tr.shape[1], n_classes, lam, args)
    keep_best = KeepBestWeights()
    # Stop on val_loss (smooth signal; val accuracy on a small set moves in
    # steps and can plateau while the model is still improving), but keep the
    # epoch with the best val accuracy (KeepBestWeights above).
    early = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=args.patience,
        restore_best_weights=False
    )
    hist = model.fit(X_tr, y_tr,
                     validation_data=(X_val, y_val),
                     epochs=args.epochs,
                     batch_size=args.batch_size,
                     callbacks=[keep_best, early],
                     shuffle=True,
                     verbose=2)   # one line per epoch (no progress bars in logs)

    proba = model.predict(X_val, verbose=0)
    val_acc = accuracy_score(y_val, proba.argmax(1))
    # Plain cross-entropy (without the L2 term), comparable across lambdas
    val_ce = log_loss(y_val, proba, labels=np.arange(n_classes))
    return model, {
        "val_accuracy": val_acc,
        "val_cross_entropy": val_ce,
        "best_epoch": keep_best.best_epoch,
        "epochs_run": len(hist.history["loss"]),
    }


# --------------------------------------------------------------------------
# Embeddings: save + PCA / t-SNE plots
# --------------------------------------------------------------------------
def save_and_plot_embeddings(model, X_test_s, y_test, y_pred, class_names,
                             seed, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    emb_model = keras.Model(model.input,
                            model.get_layer(embedding_layer_name()).output)
    emb = emb_model.predict(X_test_s, verbose=0)

    # Raw embeddings
    np.save(os.path.join(out_dir, f"test_embeddings_seed{seed}.npy"), emb)
    emb_df = pd.DataFrame(emb, columns=[f"emb_{i}" for i in range(emb.shape[1])])
    emb_df.insert(0, "predicted", class_names[y_pred])
    emb_df.insert(0, "subject", class_names[y_test])
    emb_df.to_csv(os.path.join(out_dir, f"test_embeddings_seed{seed}.csv"),
                  index=False)

    # PCA
    pca = PCA(n_components=2, random_state=seed)
    emb_pca = pca.fit_transform(emb)
    var = pca.explained_variance_ratio_ * 100

    # t-SNE (perplexity must be < n_samples)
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

    # Plot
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
    fig.suptitle(f"DNN embeddings (last hidden layer, {emb.shape[1]}-d) "
                 f"- test set, seed {seed}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"test_embeddings_pca_tsne_seed{seed}.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)

    model.save(os.path.join(out_dir, f"dnn_seed{seed}.keras"))
    print(f"  Embeddings, projections and plots saved to {out_dir}/")


# --------------------------------------------------------------------------
# I/O helpers (same as the ML benchmark)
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
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    data = pd.read_csv(args.data)
    X = data.drop(columns=["Subject", "Recording"]).to_numpy(dtype=np.float32)
    le = LabelEncoder()
    Y = le.fit_transform(data["Subject"])
    class_names = le.classes_
    n_classes = len(class_names)
    print(f"[seed={seed}] Features: {X.shape}, classes: {n_classes}")

    # 1) Same train/test split as the ML benchmark
    X_trainfull, X_test, Y_trainfull, Y_test = train_test_split(
        X, Y, test_size=args.test_size, random_state=seed, stratify=Y
    )
    # 2) Train / validation split of the training part
    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X_trainfull, Y_trainfull, test_size=args.val_size,
        random_state=seed, stratify=Y_trainfull
    )
    print(f"[seed={seed}] train={len(Y_tr)}  val={len(Y_val)}  test={len(Y_test)}")

    # 3) Standardize with statistics of the train part only
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)

    # 4) Tune lambda on validation
    t0 = time.time()
    results = []
    best = None
    for lam in args.lambdas:
        model, r = train_with_validation(seed, lam, X_tr_s, Y_tr, X_val_s, Y_val,
                                         n_classes, args)
        r["lambda"] = lam
        results.append(r)
        print(f"  lambda={lam:<8g} val_acc={r['val_accuracy']:.4f}  "
              f"val_CE={r['val_cross_entropy']:.4f}  "
              f"best_epoch={r['best_epoch']}/{r['epochs_run']}")
        append_row(args.tuning_out, {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "seed": seed, "lambda": lam,
            "val_accuracy": round(r["val_accuracy"], 6),
            "val_cross_entropy": round(r["val_cross_entropy"], 6),
            "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
        })
        # Highest val accuracy; ties broken by lower val cross-entropy
        key = (r["val_accuracy"], -r["val_cross_entropy"])
        if best is None or key > best[0]:
            best = (key, lam, r, model)

    _, best_lam, best_r, best_model = best
    print(f"  Best lambda : {best_lam:g}  (val_acc={best_r['val_accuracy']:.4f})")

    # Optional refit on train+val for the selected number of epochs
    test_scaler = scaler
    if args.refit_full:
        test_scaler = StandardScaler().fit(X_trainfull)
        X_full_s = test_scaler.transform(X_trainfull).astype(np.float32)
        best_model = fresh_model(seed, X.shape[1], n_classes, best_lam, args)
        best_model.fit(X_full_s, Y_trainfull, epochs=best_r["best_epoch"],
                       batch_size=args.batch_size, shuffle=True, verbose=0)
        print(f"  Refit on train+val for {best_r['best_epoch']} epochs")
    fit_time = time.time() - t0

    # 5) Evaluate on the untouched test set
    X_test_s = test_scaler.transform(X_test).astype(np.float32)
    Y_pred = best_model.predict(X_test_s, verbose=0).argmax(1)

    acc = accuracy_score(Y_test, Y_pred)
    prec = precision_score(Y_test, Y_pred, average=args.average, zero_division=0)
    rec = recall_score(Y_test, Y_pred, average=args.average, zero_division=0)
    f1 = f1_score(Y_test, Y_pred, average=args.average, zero_division=0)
    print(f"  Test  acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  f1={f1:.4f}")
    print(f"  Time: {fit_time:.1f}s")

    append_row(args.out, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "model": "DNN",
        "val_size": args.val_size,
        "val_accuracy": round(best_r["val_accuracy"], 6),
        "val_cross_entropy": round(best_r["val_cross_entropy"], 6),
        "best_epoch": best_r["best_epoch"],
        "refit_full": args.refit_full,
        "test_accuracy": round(acc, 6),
        f"test_precision_{args.average}": round(prec, 6),
        f"test_recall_{args.average}": round(rec, 6),
        f"test_f1_{args.average}": round(f1, 6),
        "fit_time_sec": round(fit_time, 2),
        "best_params": json.dumps({"lambda": best_lam, "lr": args.lr,
                                   "batch_size": args.batch_size}),
    })

    # 6) Embeddings before the classification layer (test set)
    if args.save_embeddings:
        save_and_plot_embeddings(best_model, X_test_s, Y_test, Y_pred,
                                 class_names, seed,
                                 os.path.join(args.emb_dir, f"seed{seed}"))

    print(f"\n[seed={seed}] Results appended to {args.out} "
          f"(per-lambda scores in {args.tuning_out})")


if __name__ == "__main__":
    main()