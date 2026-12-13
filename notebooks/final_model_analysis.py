"""Extra analysis of the final random forest (settings from model_training_and_evaluation.ipynb).

  1. Learning curve + train-vs-validation check: the final settings fitted on growing slices of the
     training data, scored on the rows they were fitted on and on the validation set.
  2. Final model: fitted on train + validation, scored on the test set with threshold 0.45
     (same as the notebook). The notebook's test results are stored next to it for comparison
     (a different software environment can shift the last digits).
  3. Group analysis on the test set: by airline, departure period, month and origin airport.
  4. Error analysis on the test set with fields that are NOT model inputs: the arrival delay in
     minutes and the BTS delay-cause fields. They are taken from data/raw/ by replaying the
     preprocessing steps, and every test row is checked against data/processed/test_data.csv
     before use (the script stops if any row does not match).
  5. Counts of flights removed by preprocessing (missing target, cancelled, diverted).

Output in results/final_model/: analysis_results.json, learning_curve.png, error_analysis.png
(read by the training notebook). test_probabilities.npy is also written there but not committed.

Usage (from the repo root, after data_preprocessing.ipynb):
  .venv/bin/python notebooks/final_model_analysis.py
"""

import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

warnings.filterwarnings("ignore")

SEED = 403
RF_JOBS = 6            # cores (does not change the results)
THRESHOLD = 0.45       # chosen on validation in the notebook
FINAL_PARAMS = dict(n_estimators=50, max_depth=15, min_samples_split=500, min_samples_leaf=25,
                    max_features="sqrt", class_weight="balanced_subsample", random_state=SEED)
FRACTIONS = [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]
AIRPORTS = ["BOS", "EWR", "JFK", "PHL"]
CAUSES = {"CARRIER_DELAY": "Carrier", "WEATHER_DELAY": "Weather", "NAS_DELAY": "National Aviation System",
          "SECURITY_DELAY": "Security", "LATE_AIRCRAFT_DELAY": "Late aircraft"}
CARRIER_NAMES = {"AA": "American", "AS": "Alaska", "B6": "JetBlue", "DL": "Delta", "F9": "Frontier",
                 "G4": "Allegiant", "HA": "Hawaiian", "MQ": "Envoy", "NK": "Spirit", "OH": "PSA",
                 "OO": "SkyWest", "UA": "United", "WN": "Southwest", "YX": "Republic", "9E": "Endeavor"}
# Notebook's final test results (model_training_and_evaluation.ipynb), for the refit check
NOTEBOOK_TEST = {"f1": 0.43576009799371557, "roc_auc": 0.6576568961463067,
                 "precision": 0.3014061233725911, "recall": 0.7862261146496815}

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "final_model"

# Chart style: reference palette slots 1-2, gray text inks, recessive grid
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def log(msg):
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def metrics(y, prob, threshold=THRESHOLD):
    y = np.asarray(y)
    prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "flights": int(len(y)), "late_rate": float(y.mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, prob)) if both else None,
        "pr_auc": float(average_precision_score(y, prob)) if both else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def one_hot_label(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    return df[cols].idxmax(axis=1).str[len(prefix):]


def style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)


# --------------------------------------------------------------------------------------------
# 1. Learning curve and train-vs-validation check
# --------------------------------------------------------------------------------------------
def learning_curve(X_train, y_train, X_val, y_val):
    rows = []
    for frac in FRACTIONS:
        if frac < 1:
            X_fit = X_train.sample(frac=frac, random_state=SEED)
            y_fit = y_train.loc[X_fit.index]
        else:  # full training set in its original order (same fit as the notebook's threshold cell)
            X_fit, y_fit = X_train, y_train
        t0 = time.time()
        model = RandomForestClassifier(**FINAL_PARAMS, n_jobs=RF_JOBS).fit(X_fit, y_fit)
        train_m = metrics(y_fit, model.predict_proba(X_fit)[:, 1])
        val_m = metrics(y_val, model.predict_proba(X_val)[:, 1])
        rows.append({"fraction": frac, "train_rows": int(len(y_fit)), "fit_seconds": round(time.time() - t0, 1),
                     "train": train_m, "validation": val_m})
        log(f"  {frac:>4.0%} ({len(y_fit):,} rows): ROC AUC train {train_m['roc_auc']:.4f} / val {val_m['roc_auc']:.4f}"
            f" | F1 train {train_m['f1']:.4f} / val {val_m['f1']:.4f}")
    return rows


def plot_learning_curve(rows, path, val_late_rate, train_late_rate):
    n = [r["train_rows"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), dpi=150)
    for ax, key, title in ((axes[0], "roc_auc", "ROC AUC"), (axes[1], "f1", "F1-score (threshold 0.45)")):
        tr = [r["train"][key] for r in rows]
        va = [r["validation"][key] for r in rows]
        ax.plot(n, tr, color=BLUE, linewidth=2, marker="o", markersize=5, label="Rows the model was fitted on")
        ax.plot(n, va, color=ORANGE, linewidth=2, marker="o", markersize=5, label="Validation set")
        ax.set_xscale("log")
        ticks = [x for x in n if x != n[-2]]  # skip the 75% point so labels do not collide
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{x / 1000:.0f}k" for x in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Training rows (log scale)")
        ax.set_title(title, fontsize=11, loc="left")
        # direct labels at the right end
        ax.annotate(f"Train {tr[-1]:.3f}", (n[-1], tr[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
        ax.annotate(f"Val {va[-1]:.3f}", (n[-1], va[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
        lo, hi = min(tr + va), max(tr + va)
        pad = (hi - lo) * 0.15
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(n[0] * 0.8, n[-1] * 1.9)
        style_axes(ax)
    axes[1].text(0.0, -0.27, f"Validation has more late flights ({val_late_rate:.1%} vs {train_late_rate:.1%} in "
                 "training), which raises F1 on its own.", transform=axes[1].transAxes, fontsize=8, color=TEXT2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper right", ncol=2, labelcolor=TEXT)
    fig.suptitle("Learning curve of the final random forest settings", fontsize=12, color=TEXT, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# 4/5. Replay preprocessing on the raw files to recover non-feature fields for the test rows
# --------------------------------------------------------------------------------------------
def rebuild_test_extras(test_data):
    """Return (extras for every test row, removal counts). Raises if rows do not line up."""
    usecols = ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM",
               "ORIGIN", "DEST", "CRS_DEP_TIME", "CRS_ARR_TIME", "ARR_DELAY", "ARR_DEL15", "CANCELLED",
               "DIVERTED", "CRS_ELAPSED_TIME", "DISTANCE"] + list(CAUSES)
    # Same file order and same row filters as data_preprocessing.ipynb (filtering each file first
    # keeps the same rows in the same order as filtering after concatenating)
    files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]
    parts = []
    for f in files:
        df = pd.read_csv(RAW_DIR / f, usecols=usecols)
        parts.append(df[df["ORIGIN"].isin(AIRPORTS)])
    data = pd.concat(parts, ignore_index=True)

    missing = data["ARR_DEL15"].isna()
    counts = {
        "departures_at_four_airports": int(len(data)),
        "missing_target": int(missing.sum()),
        "missing_target_cancelled": int((missing & (data["CANCELLED"] == 1)).sum()),
        "missing_target_diverted": int((missing & (data["DIVERTED"] == 1)).sum()),
    }
    data = data.dropna(subset=["ARR_DEL15"]).reset_index(drop=True)
    counts["cancelled_or_diverted_with_target"] = int(((data["CANCELLED"] != 0) | (data["DIVERTED"] != 0)).sum())
    data = data[(data["CANCELLED"] == 0) & (data["DIVERTED"] == 0)].copy()
    counts["rows_after_preprocessing"] = int(len(data))

    data = data.sort_values(["YEAR", "MONTH", "DAY_OF_MONTH"]).reset_index(drop=True)
    keys = ["OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"]
    groups = data.groupby(keys)
    data["CARRIER_FL_NUM_COUNT"] = groups.cumcount()
    data["CARRIER_FL_NUM_DELAYS"] = groups["ARR_DEL15"].cumsum() - data["ARR_DEL15"]  # = shift().cumsum(), 0 first

    test = data[(data["YEAR"] == 2026) & (data["MONTH"] >= 1) & (data["MONTH"] <= 8)].reset_index(drop=True)
    if len(test) != len(test_data):
        raise SystemExit(f"Row count mismatch: rebuilt {len(test):,} vs test_data.csv {len(test_data):,}")

    checks = {
        "YEAR": (test["YEAR"], test_data["YEAR"]),
        "MONTH": (test["MONTH"], test_data["MONTH"]),
        "DAY_OF_MONTH": (test["DAY_OF_MONTH"], test_data["DAY_OF_MONTH"]),
        "DAY_OF_WEEK": (test["DAY_OF_WEEK"], test_data["DAY_OF_WEEK"]),
        "ARR_DEL15": (test["ARR_DEL15"], test_data["ARR_DEL15"]),
        "DISTANCE": (test["DISTANCE"], test_data["DISTANCE"]),
        "CRS_ELAPSED_TIME": (test["CRS_ELAPSED_TIME"], test_data["CRS_ELAPSED_TIME"]),
        "CRS_DEP_HOUR": (test["CRS_DEP_TIME"] // 100, test_data["CRS_DEP_HOUR"]),
        "CRS_DEP_MINUTE": (test["CRS_DEP_TIME"] % 100, test_data["CRS_DEP_MINUTE"]),
        "CRS_ARR_HOUR": (test["CRS_ARR_TIME"] // 100, test_data["CRS_ARR_HOUR"]),
        "CRS_ARR_MINUTE": (test["CRS_ARR_TIME"] % 100, test_data["CRS_ARR_MINUTE"]),
        "CARRIER_FL_NUM_COUNT": (test["CARRIER_FL_NUM_COUNT"], test_data["CARRIER_FL_NUM_COUNT"]),
        "CARRIER_FL_NUM_DELAYS": (test["CARRIER_FL_NUM_DELAYS"], test_data["CARRIER_FL_NUM_DELAYS"]),
    }
    bad = {}
    for name, (a, b) in checks.items():
        if not np.array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True):
            bad[name] = int((~np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)).sum())
    for col, prefix in (("ORIGIN", "ORIGIN_"), ("DEST", "DEST_"), ("OP_UNIQUE_CARRIER", "OP_UNIQUE_CARRIER_")):
        diff = int((test[col].to_numpy() != one_hot_label(test_data, prefix).to_numpy()).sum())
        if diff:
            bad[col] = diff
    if bad:
        raise SystemExit(f"Rebuilt test rows do not match test_data.csv (mismatching rows per column): {bad}")
    log(f"  all {len(test):,} rebuilt test rows match test_data.csv on {len(checks) + 3} columns")
    return test[["ARR_DELAY"] + list(CAUSES)], counts


def error_analysis(y_test, prob, extras):
    y = np.asarray(y_test).astype(int)
    pred = (prob >= THRESHOLD).astype(int)
    late = y == 1
    delay = extras["ARR_DELAY"].to_numpy()
    if not np.all(delay[late] >= 15) or not np.all(delay[~late] < 15):
        raise SystemExit("ARR_DELAY is not consistent with ARR_DEL15")

    out = {}
    # Late flights: recall by delay length
    bands = [(15, 30, "15-29 min"), (30, 60, "30-59 min"), (60, 120, "1-2 hours"), (120, np.inf, "2+ hours")]
    rows = []
    for lo, hi, label in bands:
        m = late & (delay >= lo) & (delay < hi)
        rows.append({"band": label, "late_flights": int(m.sum()), "share_of_late": float(m.sum() / late.sum()),
                     "caught": int((pred[m] == 1).sum()), "recall": float(pred[m].mean())})
    out["late_by_delay_length"] = rows

    # Late flights: recall by main reported cause (largest of the five cause fields; a tie for the
    # largest is labelled "Tie" rather than given to one cause)
    cause_min = extras[list(CAUSES)].fillna(0)
    has_cause = cause_min.sum(axis=1).to_numpy() > 0
    tied = (cause_min.eq(cause_min.max(axis=1), axis=0).sum(axis=1) > 1).to_numpy() & has_cause
    main_cause = np.where(has_cause, cause_min.idxmax(axis=1).map(CAUSES).to_numpy(), "Not reported")
    main_cause = np.where(tied, "Tie", main_cause)
    rows = []
    for cause in list(CAUSES.values()) + ["Tie", "Not reported"]:
        m = late & (main_cause == cause)
        if m.sum() == 0:
            continue
        rows.append({"cause": cause, "late_flights": int(m.sum()), "share_of_late": float(m.sum() / late.sum()),
                     "share_of_missed": float((m & (pred == 0)).sum() / (late & (pred == 0)).sum()),
                     "recall": float(pred[m].mean())})
    out["late_by_main_cause"] = sorted(rows, key=lambda r: -r["late_flights"])
    out["late_flights_with_cause_reported"] = float(has_cause[late].mean())

    # On-time flights: how often they were flagged late, by how close they came to 15 minutes
    on_bands = [(-np.inf, 1, "On time or early"), (1, 15, "1-14 min late")]
    rows = []
    for lo, hi, label in on_bands:
        m = (~late) & (delay >= lo) & (delay < hi)
        rows.append({"band": label, "flights": int(m.sum()), "share_of_on_time": float(m.sum() / (~late).sum()),
                     "flagged_late": int((pred[m] == 1).sum()), "flagged_rate": float(pred[m].mean())})
    out["on_time_by_arrival"] = rows
    return out


def plot_error_analysis(err, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150, gridspec_kw={"width_ratios": [1, 1.15]})

    # Left: recall by delay length (vertical bars, ordered short -> long)
    bands = err["late_by_delay_length"]
    ax = axes[0]
    x = np.arange(len(bands))
    ax.bar(x, [r["recall"] for r in bands], width=0.62, color=BLUE, edgecolor="white", linewidth=2)
    for xi, r in zip(x, bands):
        ax.annotate(f"{r['recall']:.2f}", (xi, r["recall"]), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['band']}\n(n={r['late_flights']:,})" for r in bands], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of late flights caught (recall)")
    ax.set_title("By length of delay", fontsize=11, loc="left")
    style_axes(ax)

    # Right: recall by main cause (horizontal bars, largest group on top; tiny groups stay in the JSON only)
    causes = [r for r in err["late_by_main_cause"] if r["late_flights"] >= 100]
    names = {"National Aviation System": "NAS", "Tie": "Tie (2+ causes)"}
    ax = axes[1]
    y = np.arange(len(causes))[::-1]
    ax.barh(y, [r["recall"] for r in causes], height=0.62, color=BLUE, edgecolor="white", linewidth=2)
    for yi, r in zip(y, causes):
        ax.annotate(f"{r['recall']:.2f}", (r["recall"], yi), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{names.get(r['cause'], r['cause'])} (n={r['late_flights']:,})" for r in causes],
                       fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Share of late flights caught (recall)")
    ax.set_title("By main reported cause", fontsize=11, loc="left")
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)

    fig.suptitle("Which late test flights does the final model catch? (threshold 0.45)", fontsize=12,
                 color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.015, "Main cause = largest of the five BTS delay-cause fields. NAS = National Aviation System "
             "(air traffic control, airport operations, heavy traffic, non-extreme weather).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def group_table(labels, y, prob, order=None, names=None):
    labels = pd.Series(np.asarray(labels))
    keys = order if order is not None else sorted(labels.unique())
    rows = []
    for k in keys:
        m = (labels == k).to_numpy()
        if m.sum() == 0:
            continue
        rows.append({"group": names.get(k, k) if names else str(k), "code": str(k), **metrics(y[m], prob[m])})
    return rows


def main():
    t_start = time.time()
    log(f"python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__}")
    train_data = pd.read_csv(DATA_DIR / "train_data.csv")
    val_data = pd.read_csv(DATA_DIR / "val_data.csv")
    test_data = pd.read_csv(DATA_DIR / "test_data.csv")
    log(f"train {train_data.shape} | validation {val_data.shape} | test {test_data.shape}")
    X_train, y_train = train_data.drop(columns=["ARR_DEL15"]), train_data["ARR_DEL15"]
    X_val, y_val = val_data.drop(columns=["ARR_DEL15"]), val_data["ARR_DEL15"]
    X_test, y_test = test_data.drop(columns=["ARR_DEL15"]), test_data["ARR_DEL15"].to_numpy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("1. Learning curve (final settings on growing slices of the training data) ...")
    lc = learning_curve(X_train, y_train, X_val, y_val)
    plot_learning_curve(lc, OUT_DIR / "learning_curve.png", y_val.mean(), y_train.mean())

    log("2. Final model: fit on train + validation, score test ...")
    full = pd.concat([train_data, val_data], ignore_index=True)
    final = RandomForestClassifier(**FINAL_PARAMS, n_jobs=RF_JOBS).fit(full.drop(columns=["ARR_DEL15"]),
                                                                       full["ARR_DEL15"])
    prob = final.predict_proba(X_test)[:, 1]
    np.save(OUT_DIR / "test_probabilities.npy", prob)
    test_m = metrics(y_test, prob)
    log(f"  test F1 {test_m['f1']:.4f} (notebook {NOTEBOOK_TEST['f1']:.4f}) | ROC AUC {test_m['roc_auc']:.4f} "
        f"(notebook {NOTEBOOK_TEST['roc_auc']:.4f})")

    log("3. Group analysis ...")
    period = one_hot_label(test_data, "CRS_DEP_PERIOD_")
    groups = {
        "origin": group_table(one_hot_label(test_data, "ORIGIN_"), y_test, prob, order=AIRPORTS),
        "departure_period": group_table(period, y_test, prob,
                                        order=["Morning", "Afternoon", "Evening", "Night"]),
        "month": group_table(test_data["MONTH"], y_test, prob, order=list(range(1, 9)),
                             names={m: datetime(2026, m, 1).strftime("%b") for m in range(1, 9)}),
        "airline": sorted(group_table(one_hot_label(test_data, "OP_UNIQUE_CARRIER_"), y_test, prob,
                                      names=CARRIER_NAMES), key=lambda r: -r["flights"]),
    }
    for r in groups["airline"]:
        roc = "n/a" if r["roc_auc"] is None else f"{r['roc_auc']:.4f}"
        log(f"  {r['group']:<12} flights {r['flights']:>7,} | late {r['late_rate']:.3f} | F1 {r['f1']:.4f} | "
            f"ROC AUC {roc}")

    log("4/5. Rebuilding non-feature fields for the test rows from data/raw/ ...")
    extras, removed = rebuild_test_extras(test_data)
    log(f"  removed flights: {removed}")
    err = error_analysis(y_test, prob, extras)
    plot_error_analysis(err, OUT_DIR / "error_analysis.png")
    for r in err["late_by_delay_length"]:
        log(f"  late {r['band']:<10} n={r['late_flights']:>6,} recall {r['recall']:.3f}")
    for r in err["late_by_main_cause"]:
        log(f"  cause {r['cause']:<20} n={r['late_flights']:>6,} recall {r['recall']:.3f} "
            f"share of missed {r['share_of_missed']:.3f}")
    for r in err["on_time_by_arrival"]:
        log(f"  on-time {r['band']:<16} n={r['flights']:>7,} flagged late {r['flagged_rate']:.3f}")

    payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__},
        "final_params": {k: v for k, v in FINAL_PARAMS.items()},
        "threshold": THRESHOLD,
        "learning_curve": lc,
        "final_test": test_m,
        "notebook_final_test": NOTEBOOK_TEST,
        "groups": groups,
        "error_analysis": err,
        "removed_flights": removed,
    }
    tmp = OUT_DIR / "analysis_results.tmp"
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(OUT_DIR / "analysis_results.json")
    log(f"Saved results/final_model/ | total {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
