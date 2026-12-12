"""Train the price model.   Usage:  python train.py [--data path/to/listings.csv]

Workflow
--------
1. Clean the listings (duplicates, implausible sizes, listing typos).
2. Hold out 15% of the *localities* as a test set. Splitting by locality (not by row) matters: the same
   housing project appears in many listings, so a random split would let the model "peek" at the
   project it is tested on and look better than it really is.
3. Compare candidate models with locality-grouped cross-validation and diagnose each one:
     underfit : cannot even explain the data it was trained on / unseen localities (low R2)
     overfit  : much better on its training data than on unseen localities (large train-vs-CV gap)
4. Pick the most accurate candidate that is neither, build an uncertainty band from out-of-sample
   errors, score once on the untouched test set, refit on all data and save.
"""
import argparse
import json
import time
import warnings

import joblib
import numpy as np
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from src.config import DATA_PATH, METRICS_PATH, MODEL_PATH, SEED
from src.data import clean, load_raw
from src.model import COLUMNS_3, COLUMNS_6, PriceEstimator, Regressor

warnings.filterwarnings("ignore")

UNDERFIT_BELOW_R2 = 0.85     # cross-validated R2 (log price) below this -> too simple
UNDERFIT_BEHIND_BEST = 0.02  # ... or this far behind the best candidate -> misses structure others capture
OVERFIT_ABOVE_GAP = 0.025    # train R2 minus cross-validated R2 above this -> memorising

BOOST = dict(max_iter=600, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
CANDIDATES = {
    "Linear · 3 inputs (region, BHK, area)": Regressor("ridge", COLUMNS_3),
    "Linear · 6 inputs": Regressor("ridge", COLUMNS_6),
    "Boosting · 3 inputs": Regressor("hgb", COLUMNS_3, dict(learning_rate=0.06, max_leaf_nodes=31,
                                                              min_samples_leaf=40, l2_regularization=1.0, **BOOST)),
    "Boosting · too simple": Regressor("hgb", COLUMNS_6, dict(max_depth=2, max_iter=30, learning_rate=0.1)),
    "Boosting · too complex": Regressor("hgb", COLUMNS_6, dict(max_leaf_nodes=127, min_samples_leaf=2,
                                                                l2_regularization=0.0, learning_rate=0.15,
                                                                max_iter=300)),
    "Boosting · balanced A": Regressor("hgb", COLUMNS_6, dict(learning_rate=0.06, max_leaf_nodes=31,
                                                                min_samples_leaf=40, l2_regularization=1.0, **BOOST)),
    "Boosting · balanced B": Regressor("hgb", COLUMNS_6, dict(learning_rate=0.08, max_leaf_nodes=15,
                                                                min_samples_leaf=80, l2_regularization=5.0, **BOOST)),
    "Boosting · balanced C": Regressor("hgb", COLUMNS_6, dict(learning_rate=0.08, max_leaf_nodes=20,
                                                                min_samples_leaf=120, l2_regularization=10.0, **BOOST)),
    "Boosting · balanced D": Regressor("hgb", COLUMNS_6, dict(learning_rate=0.1, max_leaf_nodes=10,
                                                                min_samples_leaf=60, l2_regularization=3.0, **BOOST)),
}


def scores(y_log, p_log):
    ape = np.abs(np.exp(p_log - y_log) - 1)           # absolute % error of the price
    return {"r2": float(r2_score(y_log, p_log)), "rmse_log": float(np.sqrt(np.mean((y_log - p_log) ** 2))),
            "mean_pct_error": float(ape.mean()), "median_pct_error": float(np.median(ape)),
            "within_20pct": float((ape <= 0.2).mean())}


def diagnose(train_r2, cv_r2, best_cv_r2):
    if train_r2 - cv_r2 > OVERFIT_ABOVE_GAP:
        return "overfit"
    if cv_r2 < UNDERFIT_BELOW_R2 or cv_r2 < best_cv_r2 - UNDERFIT_BEHIND_BEST:
        return "underfit"
    return "ok"


def cross_validate(model, df, y, groups, n_splits=4):
    oof, train_r2 = np.zeros(len(df)), []
    for tr, va in GroupKFold(n_splits).split(df, y, groups):
        fitted = type(model)(model.kind, model.columns, model.params).fit(df.iloc[tr], y[tr])
        train_r2.append(r2_score(y[tr], fitted.predict(df.iloc[tr])))
        oof[va] = fitted.predict(df.iloc[va])
    out = scores(y, oof)
    out.update(train_r2=float(np.mean(train_r2)), gap=float(np.mean(train_r2)) - out["r2"], oof=oof)
    return out


def main(data_path=DATA_PATH):
    t0 = time.time()
    df, report = clean(load_raw(data_path))
    y = np.log(df["price_lakh"].to_numpy())
    groups = df["locality"].to_numpy()
    tr_idx, te_idx = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(df, y, groups))
    dev, test, y_dev, y_test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True), y[tr_idx], y[te_idx]
    print(f"Listings: {report['raw_rows']:,} raw -> {report['unique_rows']:,} unique -> {report['clean_rows']:,} clean"
          f" | development {len(dev):,} / test {len(test):,} (unseen localities)\n")

    # ---- 1. compare and diagnose candidates
    table, oofs = [], {}
    for name, model in CANDIDATES.items():
        r = cross_validate(model, dev, y_dev, dev["locality"].to_numpy())
        oofs[name] = r.pop("oof")
        r["name"] = name
        table.append(r)
        print(f"  evaluated {name:<40} ({time.time() - t0:3.0f}s)")
    best_cv = max(r["r2"] for r in table)
    for r in table:
        r["status"] = diagnose(r["train_r2"], r["r2"], best_cv)
    print()
    for r in table:
        print(f"  {r['name']:<40} train R2 {r['train_r2']:.3f} | CV R2 {r['r2']:.3f} | gap {r['gap']:+.3f} "
              f"| typical error {r['median_pct_error']:.1%} | {r['status'].upper()}")

    eligible = [r for r in table if r["status"] == "ok" and "3 inputs" not in r["name"]]
    best = min(eligible, key=lambda r: r["rmse_log"])
    print(f"\nSelected: {best['name']}")

    # ---- 2. uncertainty band from out-of-sample errors (80% of listings fall inside)
    resid = y_dev - oofs[best["name"]]
    band = (float(np.quantile(resid, 0.10)), float(np.quantile(resid, 0.90)))

    # ---- 3. honest evaluation on unseen localities
    template = CANDIDATES[best["name"]]
    fitted = Regressor(template.kind, template.columns, template.params).fit(dev, y_dev)
    p_test = fitted.predict(test)
    test_scores = scores(y_test, p_test)
    test_scores["interval_coverage"] = float(np.mean((y_test >= p_test + band[0]) & (y_test <= p_test + band[1])))
    base_t = CANDIDATES["Linear · 3 inputs (region, BHK, area)"]
    base = Regressor(base_t.kind, base_t.columns, base_t.params).fit(dev, y_dev)
    base_scores = scores(y_test, base.predict(test))
    print("Test (new localities):", {k: round(v, 3) for k, v in test_scores.items()})
    print("Baseline, 3 inputs   :", {k: round(v, 3) for k, v in base_scores.items()})

    # ---- 4. final model on all listings
    final = Regressor(template.kind, template.columns, template.params).fit(df, y)
    estimator = PriceEstimator(final, band)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(estimator, MODEL_PATH)

    area = df["area"]
    metrics = {
        "dataset": report, "train_localities": int(dev["locality"].nunique()),
        "test_rows": int(len(test)), "selected": best["name"], "candidates": table,
        "test": test_scores, "baseline_test": base_scores, "interval_log_shift": band,
        "ui": {"regions": [r for r in estimator.regions if r != "Other"],
               "default_region": df["region"].value_counts().index[0],
               "types": sorted(df["type"].unique()), "statuses": sorted(df["status"].unique()),
               "bhk": [int(df["bhk"].min()), int(df["bhk"].max())],
               "area_median": float(area.median()), "area_p01": float(area.quantile(0.01)),
               "area_p99": float(area.quantile(0.99)), "area_max": float(area.max())},
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {MODEL_PATH.name} and {METRICS_PATH.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH), help="CSV with the same columns as data/mumbai_house_prices.csv")
    main(ap.parse_args().data)
