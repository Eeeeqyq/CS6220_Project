"""Overnight kernel SVM experiments for the flight delay project.

Runs, in order:
  1. Nystroem RBF approximation + linear SVM on ALL training data (small grid).
  2. Exact RBF SVM (sklearn SVC) on a random sample of the training data (default 100,000 rows).

Every model is scored on the full validation set. Each model's decision threshold is chosen on
validation to maximize F1, the same way as the other models in the project. The test set is not
touched: the proposal reserves it for the final model only.

Results are saved to results/svm/ as soon as each run finishes, so a crash keeps earlier runs:
  svm_run.log                 progress log (read this first)
  svm_results.json            one entry per run: settings, timings, validation metrics
  val_labels.npy              validation labels, in the same order as the saved scores
  <run_id>_val_scores.npy     SVM score for every validation flight (redo thresholds/ROC later)
  <run_id>.joblib             the trained model (to score the test set later without retraining)
Rerunning the script skips runs that are already saved.

Progress: in a terminal you see an overall bar (runs done), a training bar that fills against an
ESTIMATED time (sklearn cannot report training progress; the exact SVM estimate comes from two
small timing fits), and a real scoring bar (validation rows done). Bars are hidden when output is
not a terminal (e.g. nohup); the log file always gets milestones.

Usage (from the repo root, Mac plugged in):
  caffeinate -is .venv/bin/python notebooks/svm_overnight.py              # everything
  caffeinate -is .venv/bin/python notebooks/svm_overnight.py --only exact # exact SVM only
  .venv/bin/python notebooks/svm_overnight.py --quick                     # 1-2 minute smoke test
"""

import argparse
import json
import logging
import os
import platform
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from tqdm import tqdm

SEED = 403
TARGET = "ARR_DEL15"
ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"

# 0/1 columns from one-hot encoding. They are passed through unscaled: standardizing a rare
# destination flag turns it into a huge value that would dominate RBF distances.
ONE_HOT_PREFIXES = ("ORIGIN_", "DEST_", "OP_UNIQUE_CARRIER_", "CRS_DEP_PERIOD_")

# Nystroem grid: number of landmark flights x gamma (as a multiple of the "scale" gamma)
NYSTROEM_COMPONENTS = [300, 1000]
NYSTROEM_GAMMA_MULTIPLIERS = [0.5, 1.0, 2.0]
SVM_C = 1.0

PREDICT_CHUNK = 5_000  # validation rows scored per step (drives the scoring progress bar)
CALIBRATION_SIZES = (5_000, 10_000)  # small exact-SVM fits used to estimate the big fit's time

log = logging.getLogger("svm")


# ----------------------------------------------------------------------------- setup

class TqdmHandler(logging.Handler):
    """Prints log lines above the progress bars instead of breaking them."""
    def emit(self, record):
        tqdm.write(self.format(record), file=sys.stdout)


def setup_logging(out_dir: Path) -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(out_dir / "svm_run.log"), TqdmHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)


def fmt_minutes(seconds) -> str:
    if seconds is None:
        return "unknown"
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


class TimedBar:
    """Progress bar for a step that cannot report its own progress (model.fit).

    The bar fills against an ESTIMATED duration and shows elapsed time and the estimated time
    left. With no estimate it just shows elapsed time. If the step runs past the estimate,
    the bar stays at 99% and says so.
    """
    def __init__(self, label: str, estimate_seconds=None):
        self.estimate = estimate_seconds
        self.start = time.time()
        self._stop = threading.Event()
        self.bar = tqdm(total=100 if estimate_seconds else None, desc=label, position=1, leave=False, disable=None,
                        bar_format="{desc}: {percentage:3.0f}%|{bar}| {postfix}" if estimate_seconds
                        else "{desc}: {postfix}")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.wait(2):
            elapsed = time.time() - self.start
            if self.estimate:
                pct = min(99, 100 * elapsed / self.estimate)
                self.bar.n = int(pct)
                left = self.estimate - elapsed
                note = (f"~{fmt_minutes(left)} left (estimate)" if left > 0
                        else f"over estimate by {fmt_minutes(-left)}")
                self.bar.set_postfix_str(f"elapsed {fmt_minutes(elapsed)}, {note}", refresh=False)
            else:
                self.bar.set_postfix_str(f"elapsed {fmt_minutes(elapsed)} (no estimate yet)", refresh=False)
            self.bar.refresh()

    def close(self) -> float:
        self._stop.set()
        self._thread.join()
        self.bar.close()
        return time.time() - self.start


def load_results(path: Path) -> list:
    return json.loads(path.read_text()) if path.exists() else []


def save_results(path: Path, results: list) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    os.replace(tmp, path)  # atomic: a crash mid-write never corrupts the file


# ----------------------------------------------------------------------------- data

def load_split(name: str, nrows=None) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}_data.csv"
    log.info(f"Loading {path} ...")
    df = pd.read_csv(path, nrows=nrows)
    log.info(f"  {name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def check_processed_data(train: pd.DataFrame) -> None:
    """Refuse to run on old processed files (buggy history or leaky route features)."""
    required = ["CARRIER_ROUTE_DELAYS", "CARRIER_ROUTE_COUNT", "CARRIER_ROUTE_DELAY_RATE",
                "CARRIER_FL_NUM_DELAY_RATE"]
    missing = [c for c in required if c not in train.columns]
    if missing:
        raise SystemExit(f"Processed data is missing {missing}. Rerun data_preprocessing.ipynb first.")

    # Leak-free route history means every flight of the same airline + route on the same day
    # has the same route history (it only uses earlier days).
    def which(prefix):
        cols = [c for c in train.columns if c.startswith(prefix)]
        return train[cols].to_numpy().argmax(axis=1)

    keys = pd.DataFrame({
        "carrier": which("OP_UNIQUE_CARRIER_"), "origin": which("ORIGIN_"), "dest": which("DEST_"),
        "year": train["YEAR"], "month": train["MONTH"], "day": train["DAY_OF_MONTH"],
        "count": train["CARRIER_ROUTE_COUNT"],
    })
    worst = keys.groupby(["carrier", "origin", "dest", "year", "month", "day"])["count"].nunique().max()
    if worst > 1:
        raise SystemExit("Route history differs between flights on the same day: the processed data "
                         "still has the same-day leak. Rerun the fixed data_preprocessing.ipynb first.")
    log.info("Processed data check passed (fixed history features, no same-day route leak).")


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=[TARGET]).astype(np.float32)
    y = df[TARGET].astype(int).to_numpy()
    return X, y


def make_preprocessor(columns) -> ColumnTransformer:
    one_hot = [c for c in columns if c.startswith(ONE_HOT_PREFIXES)]
    numeric = [c for c in columns if c not in one_hot]
    return ColumnTransformer(
        [("scale", StandardScaler(), numeric), ("one_hot", "passthrough", one_hot)],
        sparse_threshold=0.0,
    )


def scale_gamma(X_train: pd.DataFrame) -> float:
    """sklearn's gamma='scale' (1 / (n_features * variance)), on the preprocessed features."""
    Xt = make_preprocessor(X_train.columns).fit_transform(X_train)
    return float(1.0 / (Xt.shape[1] * Xt.var()))


# ----------------------------------------------------------------------------- evaluation

def evaluate(y_val: np.ndarray, scores: np.ndarray) -> dict:
    """Pick the F1-maximizing threshold on validation, then report all project metrics."""
    precision, recall, thresholds = precision_recall_curve(y_val, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    threshold = float(thresholds[f1.argmax()])
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "f1": f1_score(y_val, y_pred, zero_division=0),
        "precision": precision_score(y_val, y_pred, zero_division=0),
        "recall": recall_score(y_val, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_val, y_pred),
        "roc_auc": roc_auc_score(y_val, scores),
        "pr_auc": average_precision_score(y_val, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def score_in_chunks(model, X_val: pd.DataFrame, label: str) -> np.ndarray:
    """Score validation rows in chunks with a real progress bar (rows done / rows total)."""
    parts, start, next_log = [], time.time(), 0.25
    with tqdm(total=len(X_val), desc=f"{label} scoring validation", unit="rows", unit_scale=True,
              position=1, leave=False, disable=None) as bar:
        for i in range(0, len(X_val), PREDICT_CHUNK):
            chunk = X_val.iloc[i:i + PREDICT_CHUNK]
            parts.append(model.decision_function(chunk))
            bar.update(len(chunk))
            done = bar.n / len(X_val)
            if done >= next_log:  # milestones for the log file (every 25%)
                elapsed = time.time() - start
                log.info(f"  [{label}] scored {done:.0%} of validation "
                         f"({fmt_minutes(elapsed)} elapsed, ~{fmt_minutes(elapsed / done * (1 - done))} left)")
                while next_log <= done:
                    next_log += 0.25
    return np.concatenate(parts)


def run_one(run_id, kind, params, build_model, X_fit, y_fit, X_val, y_val,
            out_dir, results, results_path, fit_estimate=None) -> dict:
    if any(r["run_id"] == run_id and r.get("status") == "done" for r in results):
        log.info(f"Skipping {run_id}: already saved.")
        return next(r for r in results if r["run_id"] == run_id)
    log.info(f"=== {run_id} | {kind} | train rows {len(X_fit):,} | {params}"
             + (f" | estimated training time {fmt_minutes(fit_estimate)}" if fit_estimate else ""))
    entry = {"run_id": run_id, "kind": kind, "params": params, "train_rows": int(len(X_fit)),
             "started": datetime.now().isoformat(timespec="seconds")}
    try:
        model = build_model()
        timer = TimedBar(f"{run_id} training", fit_estimate)
        try:
            model.fit(X_fit, y_fit)
        finally:
            fit_seconds = timer.close()
        entry["train_minutes"] = round(fit_seconds / 60, 2)
        if fit_estimate:
            entry["train_estimate_minutes"] = round(fit_estimate / 60, 2)
        log.info(f"  trained in {fmt_minutes(fit_seconds)}")

        t0 = time.time()
        scores = score_in_chunks(model, X_val, run_id)
        entry["predict_minutes"] = round((time.time() - t0) / 60, 2)

        svm = model.named_steps["svm"]
        if hasattr(svm, "n_support_"):
            entry["n_support_vectors"] = int(svm.n_support_.sum())

        np.save(out_dir / f"{run_id}_val_scores.npy", scores.astype(np.float32))
        joblib.dump(model, out_dir / f"{run_id}.joblib", compress=3)
        entry["validation"] = evaluate(y_val, scores)
        entry["status"] = "done"
        v = entry["validation"]
        log.info(f"  DONE {run_id}: F1 {v['f1']:.4f} | precision {v['precision']:.4f} | "
                 f"recall {v['recall']:.4f} | ROC AUC {v['roc_auc']:.4f} | PR AUC {v['pr_auc']:.4f}")
    except Exception as exc:  # keep going with the next run, but record what failed
        entry["status"] = "failed"
        entry["error"] = f"{type(exc).__name__}: {exc}"
        log.exception(f"  FAILED {run_id}")
    entry["finished"] = datetime.now().isoformat(timespec="seconds")
    results[:] = [r for r in results if r["run_id"] != run_id] + [entry]
    save_results(results_path, results)
    return entry


def estimate_exact_fit_seconds(X_train, y_train, gamma, target_size) -> float:
    """Time two small exact-SVM fits and extrapolate to target_size.

    SVM training grows faster than linearly with rows; the growth rate is measured from the
    two small fits (clamped to a sensible range), so the estimate is rough.
    """
    times = []
    for n in CALIBRATION_SIZES:
        Xs, _, ys, _ = train_test_split(X_train, y_train, train_size=n, stratify=y_train,
                                        random_state=SEED)
        model = Pipeline([("prep", make_preprocessor(X_train.columns)),
                          ("svm", SVC(kernel="rbf", C=SVM_C, gamma=gamma, class_weight="balanced",
                                      cache_size=4000))])
        t0 = time.time()
        model.fit(Xs, ys)
        times.append(time.time() - t0)
    (n1, n2), (t1, t2) = CALIBRATION_SIZES, times
    growth = float(np.clip(np.log(t2 / t1) / np.log(n2 / n1), 1.5, 3.0))
    estimate = t2 * (target_size / n2) ** growth
    log.info(f"Exact SVM calibration: {n1:,} rows {t1:.1f}s, {n2:,} rows {t2:.1f}s, growth ~n^{growth:.2f} "
             f"-> estimated training time for {target_size:,} rows: {fmt_minutes(estimate)}")
    return estimate


# ----------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["all", "nystroem", "exact"], default="all")
    parser.add_argument("--exact-size", type=int, default=100_000,
                        help="training rows for the exact RBF SVM (default 100000)")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test on a small slice, saved to results/svm_quick/")
    args = parser.parse_args()

    out_dir = ROOT / "results" / ("svm_quick" if args.quick else "svm")
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir)
    results_path = out_dir / "svm_results.json"
    results = load_results(results_path)

    log.info(f"Start | python {platform.python_version()} | scikit-learn {sklearn.__version__} | "
             f"output {out_dir}")

    nrows = 30_000 if args.quick else None
    train = load_split("train", nrows)
    val = load_split("val", nrows)
    check_processed_data(train)

    X_train, y_train = split_xy(train)
    X_val, y_val = split_xy(val)
    del train, val
    np.save(out_dir / "val_labels.npy", y_val.astype(np.int8))

    gamma = scale_gamma(X_train)
    log.info(f"Base gamma ('scale' on preprocessed features): {gamma:.6f}")
    log.info(f"Train late rate {y_train.mean():.4f} | validation late rate {y_val.mean():.4f}")

    components = [100] if args.quick else NYSTROEM_COMPONENTS
    exact_size = 3_000 if args.quick else args.exact_size
    planned = (len(components) * len(NYSTROEM_GAMMA_MULTIPLIERS) if args.only in ("all", "nystroem") else 0) \
        + (1 if args.only in ("all", "exact") else 0)
    overall = tqdm(total=planned, desc="All runs", unit="run", position=0, disable=None)
    seconds_per_component = None  # learned from the first Nystroem run, used to estimate the rest

    # 1. Nystroem RBF approximation on all training data (fast; runs first)
    if args.only in ("all", "nystroem"):
        for n_comp in components:
            for mult in NYSTROEM_GAMMA_MULTIPLIERS:
                g = gamma * mult
                params = {"n_components": n_comp, "gamma": g, "gamma_multiplier": mult, "C": SVM_C}

                def build(n_comp=n_comp, g=g):
                    return Pipeline([
                        ("prep", make_preprocessor(X_train.columns)),
                        ("rbf_features", Nystroem(kernel="rbf", gamma=g, n_components=n_comp,
                                                  random_state=SEED)),
                        ("svm", LinearSVC(C=SVM_C, class_weight="balanced", max_iter=5000,
                                          random_state=SEED)),
                    ])

                estimate = seconds_per_component * n_comp if seconds_per_component else None
                entry = run_one(f"nystroem_c{n_comp}_g{mult}", "Nystroem RBF + LinearSVC", params, build,
                                X_train, y_train, X_val, y_val, out_dir, results, results_path,
                                fit_estimate=estimate)
                if entry.get("status") == "done" and seconds_per_component is None:
                    seconds_per_component = entry["train_minutes"] * 60 / n_comp
                overall.update(1)

    # 2. Exact RBF SVM on a stratified random sample (slow; runs last)
    if args.only in ("all", "exact"):
        size = min(exact_size, len(X_train))
        if size < len(X_train):
            X_fit, _, y_fit, _ = train_test_split(X_train, y_train, train_size=size,
                                                  stratify=y_train, random_state=SEED)
        else:
            X_fit, y_fit = X_train, y_train
        params = {"sample_size": size, "gamma": gamma, "C": SVM_C, "kernel": "rbf"}

        def build_exact():
            return Pipeline([
                ("prep", make_preprocessor(X_train.columns)),
                ("svm", SVC(kernel="rbf", C=SVM_C, gamma=gamma, class_weight="balanced",
                            cache_size=4000, random_state=SEED)),
            ])

        run_id = f"exact_rbf_{size // 1000}k"
        already = any(r["run_id"] == run_id and r.get("status") == "done" for r in results)
        estimate = None if already or args.quick else estimate_exact_fit_seconds(X_train, y_train, gamma, size)
        run_one(run_id, "Exact RBF SVC", params, build_exact,
                X_fit, y_fit, X_val, y_val, out_dir, results, results_path, fit_estimate=estimate)
        overall.update(1)

    overall.close()

    done = [r for r in results if r.get("status") == "done"]
    log.info(f"Finished. {len(done)} run(s) saved in {results_path}")
    for r in sorted(done, key=lambda r: -r["validation"]["f1"]):
        v = r["validation"]
        log.info(f"  {r['run_id']:<28} F1 {v['f1']:.4f}  ROC AUC {v['roc_auc']:.4f}  "
                 f"PR AUC {v['pr_auc']:.4f}  train {r.get('train_minutes', '?')} min")


if __name__ == "__main__":
    main()
