"""
Subject classification on FFT features.

For a given seed:
  1. Stratified 80/20 train/test split
  2. For each model: GridSearchCV with StratifiedKFold on the TRAIN set
  3. Best model is refit on the full train set (refit=True)
  4. Evaluate on the held-out test set (accuracy, precision, recall, F1)

"""

import argparse
import fcntl
import json
import os
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, help="Random seed")
    p.add_argument("--data", type=str, default="extracted_fft_data.csv")
    p.add_argument("--out", type=str, default="fft_results.csv")
    p.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--average", type=str, default="macro",
                   choices=["macro", "weighted", "micro"],
                   help="Averaging for precision/recall/F1 (multi-class)")
    p.add_argument("--scoring", type=str, default="accuracy",
                   help="Metric used to pick best hyperparameters in CV")
    p.add_argument("--n_jobs", type=int, default=-1)
    p.add_argument("--models", type=str, nargs="+",
                   default=["RF", "KNN", "SVM", "XGB", "LDA"])
    return p.parse_args()



def build_models(seed):
    
    return {
        "RF": RandomForestClassifier(random_state=seed, n_jobs=-1),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=seed),
        "XGB": XGBClassifier(random_state=seed, n_jobs=-1,
                             tree_method="hist", eval_metric="mlogloss",    
                             objective="multi:softprob",
                             num_class=20),
        "LDA": LinearDiscriminantAnalysis(),
    }


PARAM_GRIDS = {
    "RF": {
        "clf__n_estimators": [50, 100, 200],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    },
    "KNN": {
        "clf__n_neighbors": [3, 5, 7, 9, 11],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],
    },
    # Separate grids so gamma is only searched for the RBF kernel
    "SVM": [
        {"clf__kernel": ["linear"],
         "clf__C": [0.1, 1, 10, 100]},
        {"clf__kernel": ["rbf"],
         "clf__C": [0.1, 1, 10, 100],
         "clf__gamma": [1e-3, 1e-2, 1e-1, 1]},
    ],
    "XGB": {
        "clf__learning_rate": [0.001, 0.01, 0.1],
        "clf__n_estimators": [50,100, 200],
        "clf__max_depth": [None, 10, 20],
        "clf__subsample": [0.1, 0.3, 0.5],
    },
    # 'svd' does not support shrinkage, so it gets its own grid
    "LDA": [
        {"clf__solver": ["svd"]},
        {"clf__solver": ["lsqr", "eigen"],
         "clf__shrinkage": [None, "auto", 0.1, 0.5, 0.9]},
    ],


}


def append_row(path, row):
    df = pd.DataFrame([row])
    with open(path, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0, os.SEEK_END)
        write_header = f.tell() == 0
        df.to_csv(f, header=write_header, index=False)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def clean_params(params):
   
    out = {}
    for k, v in params.items():
        k = k.replace("clf__", "")
        if isinstance(v, np.generic):
            v = v.item()
        out[k] = v
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    seed = args.seed
    np.random.seed(seed)

    
    data = pd.read_csv(args.data)
    X = data.drop(columns=["Subject", "Recording"])
    le = LabelEncoder()
    Y = le.fit_transform(data["Subject"])

    print(f"[seed={seed}] Features: {X.shape}, classes: {len(le.classes_)}")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=args.test_size, random_state=seed, stratify=Y
    )

    
    min_count = np.bincount(Y_train).min()
    if min_count < args.folds:
        raise ValueError(
            f"Smallest class has only {min_count} training samples; "
            f"reduce --folds to <= {min_count}."
        )

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=seed)
    models = build_models(seed)

    # ---------------- Loop over models ----------------
    for name in args.models:
        print(f"\n[seed={seed}] ===== {name} =====")
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", models[name]),
        ])

        search = GridSearchCV(
            estimator=pipe,
            param_grid=PARAM_GRIDS[name],
            scoring=args.scoring,
            cv=cv,
            n_jobs=args.n_jobs,
            refit=True,          # refit best params on the full training set
            error_score=np.nan,  # failed combos get NaN instead of crashing
            verbose=3,
        )

        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, Y_train)
        fit_time = time.time() - t0

        # Predict on the untouched test set
        Y_pred = search.best_estimator_.predict(X_test)

        acc = accuracy_score(Y_test, Y_pred)
        prec = precision_score(Y_test, Y_pred, average=args.average, zero_division=0)
        rec = recall_score(Y_test, Y_pred, average=args.average, zero_division=0)
        f1 = f1_score(Y_test, Y_pred, average=args.average, zero_division=0)

        best_params = clean_params(search.best_params_)
        cv_std = search.cv_results_["std_test_score"][search.best_index_]

        print(f"  Best params : {best_params}")
        print(f"  CV {args.scoring}: {search.best_score_:.4f} ± {cv_std:.4f}")
        print(f"  Test  acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  f1={f1:.4f}")
        print(f"  Time: {fit_time:.1f}s")

        append_row(args.out, {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "seed": seed,
            "model": name,
            "cv_folds": args.folds,
            f"cv_{args.scoring}_mean": round(search.best_score_, 6),
            f"cv_{args.scoring}_std": round(cv_std, 6),
            "test_accuracy": round(acc, 6),
            f"test_precision_{args.average}": round(prec, 6),
            f"test_recall_{args.average}": round(rec, 6),
            f"test_f1_{args.average}": round(f1, 6),
            "fit_time_sec": round(fit_time, 2),
            "best_params": json.dumps(best_params, default=str),
        })

    print(f"\n[seed={seed}] Results appended to {args.out}")


if __name__ == "__main__":
    main()