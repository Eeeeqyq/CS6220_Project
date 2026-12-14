"""Export everything the static demo needs into demo/site/data/.

Run from the repo root:  python demo/export_demo.py   (about 1-2 minutes)

Writes
  model.bin.gz   final Random Forest (same settings and seed as the report), as typed arrays
  model.json     feature order, tree offsets, threshold, holiday windows, names, test metrics,
                 calibration table (how often flights in each score range were actually late)
  flights.json   delay history per airline + flight number + route, and per airline + route,
                 counted over all data (Jan 2024 - Aug 2026), plus each flight's latest schedule
  replay/YYYY-MM_AIR.json   every 2026 test flight with the model's score and what happened
  parity.json    sample rows used by demo/parity_check.mjs to check the browser matches Python
"""
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))
import final_model_analysis as fma  # noqa: E402  (same final settings, threshold and names as the report)

RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
OUT = ROOT / "demo" / "site" / "data"
AIRPORTS = fma.AIRPORTS
CAUSE_COLS = list(fma.CAUSES)  # CARRIER, WEATHER, NAS, SECURITY, LATE_AIRCRAFT
CAUSE_CODES = ["Carrier", "Weather", "National Aviation System", "Security", "Late aircraft"]

# Same holiday windows as data_preprocessing.ipynb
HOLIDAYS = [
    ("Thanksgiving", "2024-11-27", "2024-12-01"), ("Thanksgiving", "2025-11-26", "2025-11-30"),
    ("Thanksgiving", "2026-11-25", "2026-11-29"),
    ("Christmas", "2024-12-22", "2024-12-26"), ("Christmas", "2025-12-22", "2025-12-26"),
    ("Christmas", "2026-12-22", "2026-12-26"),
    ("New Year", "2024-12-29", "2025-01-02"), ("New Year", "2025-12-29", "2026-01-02"),
    ("New Year", "2026-12-29", "2027-01-02"),
    ("July 4th", "2024-07-02", "2024-07-05"), ("July 4th", "2025-07-02", "2025-07-05"),
    ("July 4th", "2026-07-02", "2026-07-05"),
    ("Memorial Day", "2024-05-24", "2024-05-27"), ("Memorial Day", "2025-05-23", "2025-05-26"),
    ("Memorial Day", "2026-05-22", "2026-05-25"),
    ("Labor Day", "2024-08-30", "2024-09-02"), ("Labor Day", "2025-08-29", "2025-09-01"),
    ("Labor Day", "2026-09-04", "2026-09-07"),
]
# The notebook stops at New Year 2027. For future dates in "Check a flight", the demo carries the
# same rules into 2027 (Wed-Sun Thanksgiving, Fri-Mon Memorial and Labor Day, fixed-date others).
HOLIDAYS_2027 = [
    ("Memorial Day", "2027-05-28", "2027-05-31"), ("July 4th", "2027-07-02", "2027-07-05"),
    ("Labor Day", "2027-09-03", "2027-09-06"), ("Thanksgiving", "2027-11-24", "2027-11-28"),
    ("Christmas", "2027-12-22", "2027-12-26"), ("New Year", "2027-12-29", "2028-01-02"),
]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")))


def rebuild_raw():
    """All processed flights with their readable fields, in the same row order as data_preprocessing.ipynb."""
    usecols = ["YEAR", "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM",
               "ORIGIN", "DEST", "DEST_CITY_NAME", "CRS_DEP_TIME", "CRS_ARR_TIME", "ARR_DELAY", "ARR_DEL15",
               "CANCELLED", "DIVERTED", "CRS_ELAPSED_TIME", "DISTANCE"] + CAUSE_COLS
    files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]  # same order as the notebook
    parts = []
    for f in files:
        df = pd.read_csv(RAW_DIR / f, usecols=usecols)
        parts.append(df[df["ORIGIN"].isin(AIRPORTS)])
    data = pd.concat(parts, ignore_index=True)
    data = data.dropna(subset=["ARR_DEL15"]).reset_index(drop=True)
    data = data[(data["CANCELLED"] == 0) & (data["DIVERTED"] == 0)].copy()
    data = data.sort_values(["YEAR", "MONTH", "DAY_OF_MONTH"]).reset_index(drop=True)
    data["OP_CARRIER_FL_NUM"] = data["OP_CARRIER_FL_NUM"].astype(int)
    groups = data.groupby(["OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"])
    data["FL_COUNT"] = groups.cumcount()                                   # same as the notebook
    data["FL_DELAYS"] = groups["ARR_DEL15"].cumsum() - data["ARR_DEL15"]
    return data


def check_alignment(test_raw, test_data):
    """Stop if the rebuilt 2026 rows do not line up one-to-one with test_data.csv."""
    if len(test_raw) != len(test_data):
        raise SystemExit(f"Row count mismatch: {len(test_raw):,} vs {len(test_data):,}")
    pairs = {
        "MONTH": (test_raw["MONTH"], test_data["MONTH"]),
        "DAY_OF_MONTH": (test_raw["DAY_OF_MONTH"], test_data["DAY_OF_MONTH"]),
        "ARR_DEL15": (test_raw["ARR_DEL15"], test_data["ARR_DEL15"]),
        "DISTANCE": (test_raw["DISTANCE"], test_data["DISTANCE"]),
        "CRS_DEP_HOUR": (test_raw["CRS_DEP_TIME"] // 100, test_data["CRS_DEP_HOUR"]),
        "CRS_DEP_MINUTE": (test_raw["CRS_DEP_TIME"] % 100, test_data["CRS_DEP_MINUTE"]),
        "CRS_ARR_HOUR": (test_raw["CRS_ARR_TIME"] // 100, test_data["CRS_ARR_HOUR"]),
        "CRS_ARR_MINUTE": (test_raw["CRS_ARR_TIME"] % 100, test_data["CRS_ARR_MINUTE"]),
        "DAY_OF_WEEK": (test_raw["DAY_OF_WEEK"], test_data["DAY_OF_WEEK"]),
        "CRS_ELAPSED_TIME": (test_raw["CRS_ELAPSED_TIME"], test_data["CRS_ELAPSED_TIME"]),
        "CARRIER_FL_NUM_COUNT": (test_raw["FL_COUNT"], test_data["CARRIER_FL_NUM_COUNT"]),
        "CARRIER_FL_NUM_DELAYS": (test_raw["FL_DELAYS"], test_data["CARRIER_FL_NUM_DELAYS"]),
    }
    for name, (a, b) in pairs.items():
        if not np.array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float)):
            raise SystemExit(f"Rebuilt test rows do not match test_data.csv on {name}")
    for col, prefix in (("ORIGIN", "ORIGIN_"), ("DEST", "DEST_"), ("OP_UNIQUE_CARRIER", "OP_UNIQUE_CARRIER_")):
        if (test_raw[col].to_numpy() != fma.one_hot_label(test_data, prefix).to_numpy()).any():
            raise SystemExit(f"Rebuilt test rows do not match test_data.csv on {col}")
    log(f"  all {len(test_raw):,} rebuilt 2026 rows match test_data.csv")


def export_model(model, features, test_data, prob, y_test):
    trees = model.estimators_
    feat, thr, left, right, val, offsets = [], [], [], [], [], [0]
    for est in trees:
        t = est.tree_
        v = t.value[:, 0, :]
        feat.append(t.feature.astype(np.int16))
        thr.append(t.threshold.astype(np.float64))     # keep float64: sklearn compares float32(x) <= float64 thr
        left.append(t.children_left.astype(np.int32))
        right.append(t.children_right.astype(np.int32))
        val.append((v[:, 1] / v.sum(axis=1)).astype(np.float64))
        offsets.append(offsets[-1] + t.node_count)
    n = offsets[-1]
    # Layout: thr f64 | val f64 | left i32 | right i32 | feat i16  (each block aligned for typed arrays)
    blob = b"".join([np.concatenate(thr).tobytes(), np.concatenate(val).tobytes(),
                     np.concatenate(left).tobytes(), np.concatenate(right).tobytes(),
                     np.concatenate(feat).tobytes()])
    (OUT / "model.bin.gz").write_bytes(gzip.compress(blob, 9))
    log(f"  {len(trees)} trees, {n:,} nodes, {len(blob) / 1e6:.1f} MB raw")

    # Calibration on the 2026 test flights: share actually late in each score range
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    calib = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if m.sum() >= 200:
            calib.append({"lo": float(lo), "hi": float(hi), "flights": int(m.sum()),
                          "late_rate": round(float(y_test[m].mean()), 4)})
    pooled = [dict(c, n=c["flights"], rate=c["late_rate"]) for c in calib]
    i = 0
    while i < len(pooled) - 1:                      # pool-adjacent-violators
        a, b = pooled[i], pooled[i + 1]
        if b["rate"] < a["rate"]:
            n = a["n"] + b["n"]
            merged = {"lo": a["lo"], "hi": b["hi"], "n": n, "flights": n,
                      "rate": (a["rate"] * a["n"] + b["rate"] * b["n"]) / n}
            pooled[i:i + 2] = [merged]
            i = max(i - 1, 0)
        else:
            i += 1
    calib = [{"lo": c["lo"], "hi": c["hi"], "flights": int(c["n"]), "late_rate": round(float(c["rate"]), 4)}
             for c in pooled]
    pred = (prob >= fma.THRESHOLD).astype(int)
    metrics = {"precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
               "f1": f1_score(y_test, pred), "roc_auc": roc_auc_score(y_test, prob),
               "pr_auc": average_precision_score(y_test, prob), "late_rate": float(y_test.mean()),
               "flagged_rate": float(pred.mean()), "flights": int(len(y_test))}
    quantiles = [round(float(q), 4) for q in np.quantile(prob, np.linspace(0, 1, 101))]
    return {"n_nodes": n, "tree_offsets": offsets, "features": features, "threshold": fma.THRESHOLD,
            "params": {k: v for k, v in fma.FINAL_PARAMS.items()},
            "test_metrics": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in metrics.items()},
            "calibration": calib, "test_score_percentiles": quantiles}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log("Loading processed data ...")
    train = pd.read_csv(DATA_DIR / "train_data.csv")
    val = pd.read_csv(DATA_DIR / "val_data.csv")
    test = pd.read_csv(DATA_DIR / "test_data.csv")
    full = pd.concat([train, val], ignore_index=True)
    X_full, y_full = full.drop(columns=["ARR_DEL15"]), full["ARR_DEL15"]
    X_test, y_test = test.drop(columns=["ARR_DEL15"]), test["ARR_DEL15"].to_numpy()
    features = list(X_full.columns)

    log("Fitting the final Random Forest on train + validation (report settings) ...")
    model = RandomForestClassifier(**fma.FINAL_PARAMS, n_jobs=fma.RF_JOBS).fit(X_full, y_full)
    prob = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, (prob >= fma.THRESHOLD).astype(int))
    log(f"  test F1 {f1:.4f} (notebook {fma.NOTEBOOK_TEST['f1']:.4f})")
    if abs(f1 - fma.NOTEBOOK_TEST["f1"]) > 0.002:
        raise SystemExit("Refit does not match the notebook's final model")

    log("Exporting model ...")
    meta = export_model(model, features, test, prob, y_test)

    log("Rebuilding readable flight fields from data/raw/ ...")
    raw = rebuild_raw()
    is_test = (raw["YEAR"] == 2026) & (raw["MONTH"] <= 8)
    test_raw = raw[is_test].reset_index(drop=True)
    check_alignment(test_raw, test)

    # ---- History lookups (all data through Aug 2026) ----
    log("Building history lookups ...")
    raw["date"] = raw["YEAR"] * 10000 + raw["MONTH"] * 100 + raw["DAY_OF_MONTH"]
    fl_keys = ["OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"]
    hist = raw.groupby(fl_keys).agg(delays=("ARR_DEL15", "sum"), count=("ARR_DEL15", "size"),
                                    last=("date", "max")).reset_index()
    # Latest schedule of each flight (last row in date order)
    latest = raw.groupby(fl_keys).tail(1)[fl_keys + ["CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME",
                                                    "DISTANCE"]]
    hist = hist.merge(latest, on=fl_keys, how="left", validate="one_to_one")
    # Offer flights still flying in summer 2026 in the picker; keep everything else for lookups only
    hist["active"] = (hist["last"] >= 20260601).astype(int)
    hist = hist.sort_values(["ORIGIN", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "DEST"])
    route = raw.groupby(["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]).agg(
        delays=("ARR_DEL15", "sum"), count=("ARR_DEL15", "size")).reset_index()
    cities = (raw.drop_duplicates("DEST", keep="last").set_index("DEST")["DEST_CITY_NAME"].to_dict())
    flights = {
        "range": "Jan 2024 - Aug 2026",
        "flights": {c: (hist[col].astype(int).tolist() if col not in ("OP_UNIQUE_CARRIER", "ORIGIN", "DEST")
                        else hist[col].tolist())
                    for c, col in [("carrier", "OP_UNIQUE_CARRIER"), ("number", "OP_CARRIER_FL_NUM"),
                                   ("origin", "ORIGIN"), ("dest", "DEST"), ("delays", "delays"),
                                   ("count", "count"), ("dep", "CRS_DEP_TIME"), ("arr", "CRS_ARR_TIME"),
                                   ("elapsed", "CRS_ELAPSED_TIME"), ("distance", "DISTANCE"),
                                   ("last", "last"), ("active", "active")]},
        "routes": {"carrier": route["OP_UNIQUE_CARRIER"].tolist(), "origin": route["ORIGIN"].tolist(),
                   "dest": route["DEST"].tolist(), "delays": route["delays"].astype(int).tolist(),
                   "count": route["count"].astype(int).tolist()},
    }
    write_json(OUT / "flights.json", flights)
    log(f"  {len(hist):,} flight keys ({int(hist['active'].sum()):,} active), {len(route):,} routes")

    # ---- Replay files: every 2026 test flight ----
    log("Writing replay files ...")
    causes = test_raw[CAUSE_COLS].to_numpy(dtype=float)
    main_cause = np.full(len(test_raw), -1)
    late = test_raw["ARR_DEL15"].to_numpy() == 1
    has_cause = late & (np.nan_to_num(causes).sum(axis=1) > 0)
    mx = np.nanmax(np.where(has_cause[:, None], causes, -1), axis=1)
    ties = (causes == mx[:, None]).sum(axis=1) > 1
    main_cause[has_cause] = np.nanargmax(causes[has_cause], axis=1)
    main_cause[has_cause & ties] = 5  # tie between causes
    test_raw["prob"] = np.floor(prob * 10000).astype(int)   # score x 10,000, rounded down
    test_raw["flag"] = (prob >= fma.THRESHOLD).astype(int)  # the model's call, from the exact score
    test_raw["cause"] = main_cause
    index = []
    for (month, origin), g in test_raw.groupby(["MONTH", "ORIGIN"]):
        g = g.sort_values(["DAY_OF_MONTH", "CRS_DEP_TIME", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM"], kind="stable")
        rec = {"day": g["DAY_OF_MONTH"].tolist(), "carrier": g["OP_UNIQUE_CARRIER"].tolist(),
               "number": g["OP_CARRIER_FL_NUM"].tolist(), "dest": g["DEST"].tolist(),
               "dep": g["CRS_DEP_TIME"].astype(int).tolist(),
               "prob": g["prob"].tolist(), "flag": g["flag"].tolist(), "late": g["ARR_DEL15"].astype(int).tolist(),
               "delay": [None if pd.isna(d) else int(d) for d in g["ARR_DELAY"]],
               "cause": g["cause"].astype(int).tolist()}
        write_json(OUT / "replay" / f"2026-{month:02d}_{origin}.json", rec)
        index.append({"month": int(month), "origin": origin, "flights": int(len(g))})

    meta.update({
        "holidays": [[s, e] for _, s, e in HOLIDAYS + HOLIDAYS_2027],
        "airports": {"BOS": "Boston Logan", "EWR": "Newark Liberty", "JFK": "New York JFK",
                     "PHL": "Philadelphia"},
        "carriers": fma.CARRIER_NAMES,
        "cities": cities,
        "causes": CAUSE_CODES + ["Tie between causes"],
        "replay_index": index,
        "test_groups": {"departure_period": fma.group_table(
            fma.one_hot_label(test, "CRS_DEP_PERIOD_"), y_test, prob,
            order=["Morning", "Afternoon", "Evening", "Night"])},
    })
    write_json(OUT / "model.json", meta)

    # ---- Parity fixture: raw inputs + expected features + expected score for sample test rows ----
    rng = np.random.default_rng(fma.SEED)
    idx = np.sort(rng.choice(len(test), size=3000, replace=False))
    rows = []
    for i in idx:
        r = test_raw.iloc[i]
        rows.append({
            "input": {"origin": r["ORIGIN"], "dest": r["DEST"], "carrier": r["OP_UNIQUE_CARRIER"],
                      "date": f"{int(r['YEAR'])}-{int(r['MONTH']):02d}-{int(r['DAY_OF_MONTH']):02d}",
                      "dep": int(r["CRS_DEP_TIME"]), "arr": int(r["CRS_ARR_TIME"]),
                      "elapsed": float(r["CRS_ELAPSED_TIME"]), "distance": float(r["DISTANCE"]),
                      "flDelays": float(test.at[i, "CARRIER_FL_NUM_DELAYS"]),
                      "flCount": float(test.at[i, "CARRIER_FL_NUM_COUNT"]),
                      "routeDelays": float(test.at[i, "CARRIER_ROUTE_DELAYS"]),
                      "routeCount": float(test.at[i, "CARRIER_ROUTE_COUNT"])},
            "features": X_test.iloc[i].astype(float).tolist(),
            "prob": float(prob[i]),
        })
    write_json(OUT.parent.parent / "parity.json", {"features": features, "rows": rows})
    log(f"Done in {(time.time() - t0) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
