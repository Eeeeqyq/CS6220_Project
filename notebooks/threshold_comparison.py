"""Fair model comparison: tune the decision threshold for EVERY model on validation.

In model_training_and_evaluation.ipynb only the SVMs (and later the final random forest) get a
tuned threshold; the other models use the default (probability >= 0.5). This script refits each
model with exactly the settings used in the notebook and reports, on the validation set:

  - F1 / precision / recall at the default threshold (probability >= 0.5, or decision value >= 0 for
    the SVMs); for the non-SVM models this is what the notebook's first-pass cells report, although a
    different software environment (library versions, machine) can shift the numbers slightly
  - F1 / precision / recall at the threshold that maximizes validation F1 (same method as the SVM cell)
  - ROC AUC and PR AUC (threshold-free)

It also scores each model on the rows it was trained on, for a train-vs-validation overfitting check.
The test set is not used.

Output: results/threshold_comparison/threshold_results.json (read by the training notebook).

Usage (from the repo root, after data_preprocessing.ipynb):
  .venv/bin/python notebooks/threshold_comparison.py
"""

import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 403
RF_JOBS = 6  # number of cores for random forests (does not change the results)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
SVM_DIR = ROOT / "results" / "svm"
OUT_DIR = ROOT / "results" / "threshold_comparison"
OUT_FILE = OUT_DIR / "threshold_results.json"


def log(msg):
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def best_f1_threshold(y_true, scores):
    """Threshold that maximizes F1 on (y_true, scores), as in the notebook's SVM cell."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    return float(thresholds[f1.argmax()])


def point_metrics(y_true, y_pred):
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "predicted_late_share": float(np.mean(y_pred)),
    }


def summarize(name, stage, y_val, val_scores, val_default_pred, default_threshold,
              y_fit=None, fit_scores=None, fit_rows=None, fit_seconds=None, note=None):
    """Validation metrics at the default and the tuned threshold, plus training-set metrics."""
    val_scores = np.asarray(val_scores, dtype=float)
    tuned_thr = best_f1_threshold(y_val, val_scores)
    entry = {
        "model": name,
        "stage": stage,
        "train_rows": fit_rows,
        "fit_seconds": None if fit_seconds is None else round(fit_seconds, 1),
        "validation": {
            "default": {"threshold": default_threshold, **point_metrics(y_val, np.asarray(val_default_pred))},
            "tuned": {"threshold": tuned_thr, **point_metrics(y_val, (val_scores >= tuned_thr).astype(int))},
            "roc_auc": float(roc_auc_score(y_val, val_scores)),
            "pr_auc": float(average_precision_score(y_val, val_scores)),
        },
        "train": None,
        "note": note,
    }
    if y_fit is not None:
        fit_scores = np.asarray(fit_scores, dtype=float)
        entry["train"] = {
            "roc_auc": float(roc_auc_score(y_fit, fit_scores)),
            "pr_auc": float(average_precision_score(y_fit, fit_scores)),
            "f1_at_tuned_threshold": float(f1_score(y_fit, (fit_scores >= tuned_thr).astype(int))),
        }
    v = entry["validation"]
    log(f"  {name} [{stage}]: val F1 default {v['default']['f1']:.4f} -> tuned {v['tuned']['f1']:.4f} "
        f"(thr {tuned_thr:.4f}) | ROC AUC {v['roc_auc']:.4f} | PR AUC {v['pr_auc']:.4f}"
        + (f" | train ROC AUC {entry['train']['roc_auc']:.4f}" if entry["train"] else ""))
    return entry


def main():
    t_start = time.time()
    log(f"python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | xgboost {xgboost.__version__}")
    train_data = pd.read_csv(DATA_DIR / "train_data.csv")
    val_data = pd.read_csv(DATA_DIR / "val_data.csv")
    log(f"train {train_data.shape} | validation {val_data.shape}")

    X_train = train_data.drop(columns=["ARR_DEL15"])
    y_train = train_data["ARR_DEL15"]
    X_val = val_data.drop(columns=["ARR_DEL15"])
    y_val = val_data["ARR_DEL15"]

    # Standardized features for logistic regression and the MLP (same as the notebook)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype("float32")
    X_val_scaled = scaler.transform(X_val).astype("float32")

    # 10,000-row sample for the linear SVM (same sample as the notebook)
    X_train_sample = X_train.sample(n=10000, random_state=SEED)
    y_train_sample = y_train.loc[X_train_sample.index]
    svm_scaler = StandardScaler()
    X_train_svm_scaled = svm_scaler.fit_transform(X_train_sample).astype("float32")
    X_val_svm_scaled = svm_scaler.transform(X_val).astype("float32")

    results = []

    def run(name, stage, model, Xf, yf, Xv, kind="proba"):
        log(f"Fitting {name} [{stage}] on {len(yf):,} rows ...")
        t0 = time.time()
        model.fit(Xf, yf)
        secs = time.time() - t0
        if kind == "proba":
            fit_scores = model.predict_proba(Xf)[:, 1]
            val_scores = model.predict_proba(Xv)[:, 1]
            default_thr = 0.5
        else:  # LinearSVC: decision function, default threshold 0
            fit_scores = model.decision_function(Xf)
            val_scores = model.decision_function(Xv)
            default_thr = 0.0
        results.append(summarize(name, stage, y_val, val_scores, model.predict(Xv), default_thr,
                                 y_fit=yf, fit_scores=fit_scores, fit_rows=len(yf), fit_seconds=secs))

    # --- Baselines -----------------------------------------------------------------------------
    log("Baselines ...")
    results.append(summarize(
        "Majority Class Baseline", "first pass", y_val, np.zeros(len(y_val)), np.zeros(len(y_val), dtype=int), None,
        note="Constant score: the only possible tuned threshold predicts every flight late."))

    def hist_rate(df):
        return (df["CARRIER_FL_NUM_DELAYS"] / df["CARRIER_FL_NUM_COUNT"].replace(0, np.nan)).fillna(0)

    val_rate, train_rate = hist_rate(val_data), hist_rate(train_data)
    results.append(summarize(
        "Historical Rate Baseline", "first pass", y_val, val_rate, (val_rate >= 0.5).astype(int), 0.5,
        y_fit=y_train, fit_scores=train_rate, fit_rows=len(y_train),
        note="No training: score is the flight's past delay rate."))

    # --- First-pass models (settings from the notebook's first-pass cells) ----------------------
    run("Logistic Regression", "first pass",
        LogisticRegression(max_iter=1000, class_weight="balanced", solver="saga", random_state=SEED),
        X_train_scaled, y_train, X_val_scaled)
    run("Decision Tree", "first pass",
        DecisionTreeClassifier(criterion="gini", max_depth=15, min_samples_split=100, min_samples_leaf=50,
                               class_weight="balanced", random_state=SEED),
        X_train, y_train, X_val)
    run("Random Forest", "first pass",
        RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_split=100, min_samples_leaf=50,
                               max_features="sqrt", class_weight="balanced_subsample", n_jobs=RF_JOBS,
                               random_state=SEED),
        X_train, y_train, X_val)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    run("XGBoost", "first pass",
        XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=scale_pos_weight, tree_method="hist", eval_metric="logloss", n_jobs=2,
                      random_state=SEED),
        X_train, y_train, X_val)
    run("Neural Network (MLP)", "first pass",
        MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", alpha=0.0001,
                      batch_size=1024, learning_rate_init=0.001, max_iter=20, early_stopping=True,
                      validation_fraction=0.1, random_state=SEED),
        X_train_scaled, y_train, X_val_scaled)
    run("Linear SVM (10k sample)", "first pass",
        LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED),
        X_train_svm_scaled, y_train_sample, X_val_svm_scaled, kind="svm")

    # --- Tuned models (best hyperparameters from the notebook's tuning cells) -------------------
    run("Random Forest", "tuned",
        RandomForestClassifier(n_estimators=50, max_depth=15, min_samples_split=500, min_samples_leaf=25,
                               max_features="sqrt", class_weight="balanced_subsample", n_jobs=RF_JOBS,
                               random_state=SEED),
        X_train, y_train, X_val)
    run("Logistic Regression", "tuned",
        LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, solver="saga", random_state=SEED),
        X_train_scaled, y_train, X_val_scaled)
    run("Linear SVM (10k sample)", "tuned",
        LinearSVC(C=0.0001, class_weight="balanced", max_iter=5000, random_state=SEED),
        X_train_svm_scaled, y_train_sample, X_val_svm_scaled, kind="svm")

    # --- Kernel SVM: validation scores saved by svm_overnight.py (not retrained here) -----------
    kscores, klabels = SVM_DIR / "nystroem_c300_g0.5_val_scores.npy", SVM_DIR / "val_labels.npy"
    if kscores.exists() and klabels.exists():
        labels = np.load(klabels)
        if np.array_equal(labels, y_val.to_numpy()):
            scores = np.load(kscores)
            results.append(summarize(
                "Kernel SVM (Nystroem RBF)", "tuned", y_val, scores, (scores > 0).astype(int), 0.0,
                fit_rows=708291,
                note="Validation scores saved by svm_overnight.py; training-set metrics not computed."))
        else:
            log("Kernel SVM skipped: saved validation labels do not match val_data.csv")
    else:
        log("Kernel SVM skipped: saved scores not found in results/svm/ (run svm_overnight.py)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "pandas": pd.__version__},
        "validation_rows": int(len(y_val)),
        "validation_late_rate": float(y_val.mean()),
        "method": "Tuned threshold = threshold maximizing F1 on the validation set "
                  "(precision_recall_curve), the same for every model.",
        "results": results,
    }
    tmp = OUT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(OUT_FILE)
    log(f"Saved {OUT_FILE.relative_to(ROOT)} | total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
