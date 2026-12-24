"""Replace the hand-typed regional constants with values computed from the panel,
re-run the 2020-2024 backtest (with a persistence baseline) and refit the models.

Run from the v2 folder:  python fix_features.py
"""
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             r2_score, roc_auc_score, root_mean_squared_error)

BASE = Path(__file__).resolve().parent
PANEL = BASE / "data" / "processed" / "ghana_food_panel.parquet"
FEATS = BASE / "data" / "processed" / "ghana_model_features.parquet"
BUNDLE = BASE / "models" / "ghana_food_v2.joblib"
KCAL = {"maize": 3560, "rice": 3600, "millet": 3400, "sorghum": 3390,
        "cassava": 1120, "yam": 1010, "plantain": 890, "cocoyam": 980}
CEREALS = ["maize", "rice", "millet", "sorghum"]
NEW = ["lag1_crop_shannon_idx", "lag1_cereal_kcal_share", "lag1_pop_density_proxy"]

# Back up once, so a second run never overwrites the originals
for path in (FEATS, BUNDLE):
    backup = path.parent / (path.name + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)

# 1. Compute the features from regional crop estimates, then lag by one year
panel = pd.read_parquet(PANEL).sort_values(["region", "year"]).reset_index(drop=True)
mt = panel[[f"{c}_est_mt" for c in KCAL]].fillna(0).clip(lower=0)
mt.columns = list(KCAL)
share = mt.div(mt.sum(axis=1), axis=0)
energy = mt * pd.Series(KCAL)
panel["shannon"] = -(share * np.log(share.where(share > 0))).sum(axis=1)
panel["cereal"] = energy[CEREALS].sum(axis=1) / energy.sum(axis=1)
panel["popm"] = panel["regional_pop"] / 1e6
for new, raw in zip(NEW, ["shannon", "cereal", "popm"]):
    panel[new] = panel.groupby("region")[raw].shift(1)

df = pd.read_parquet(FEATS).drop(columns=NEW)
df = df.merge(panel[["region", "year"] + NEW], on=["region", "year"], how="left", validate="1:1")
df = df.sort_values(["year", "region"]).reset_index(drop=True)
assert not df[NEW].isna().any().any(), "Some region-years got no value"
df.to_parquet(FEATS, index=False)

bundle = joblib.load(BUNDLE)
cols = bundle["feature_cols"]
X, y, c = df[cols], df["staple_kcal_per_capita_day"], df["deficit_risk_flag"].astype(int)

def hgb():
    return HistGradientBoostingRegressor(max_iter=150, max_depth=3, min_samples_leaf=5,
                                         learning_rate=0.05, random_state=42)

def forest():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=3,
                                  class_weight="balanced", random_state=42)

# 2. Backtest: train on earlier years only, test each of 2020-2024
def backtest(make_model, target, proba=False):
    actual, pred = [], []
    for year in range(2020, 2025):
        train, test = df["year"] < year, df["year"] == year
        model = make_model().fit(X[train], target[train])
        pred.extend(model.predict_proba(X[test])[:, 1] if proba else model.predict(X[test]))
        actual.extend(target[test])
    return np.array(actual), np.array(pred)

def reg_row(name, a, p):
    return {"Model": name, "OOF_MAE_kcal": round(mean_absolute_error(a, p), 1),
            "OOF_RMSE_kcal": round(root_mean_squared_error(a, p), 1),
            "OOF_R2": round(r2_score(a, p), 3)}

holdout = df["year"].between(2020, 2024)
rows = [reg_row("Persistence (last year's value)", y[holdout], df.loc[holdout, "lag1_kcal_per_capita"]),
        reg_row("HistGradientBoosting", *backtest(hgb, y)),
        reg_row("RandomForest", *backtest(lambda: RandomForestRegressor(
            n_estimators=300, max_depth=4, min_samples_leaf=3, random_state=42), y)),
        reg_row("ExtraTrees", *backtest(lambda: ExtraTreesRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=2, random_state=42), y))]
a, p = backtest(forest, c, proba=True)
bundle["regression_metrics"] = sorted(rows, key=lambda r: r["OOF_RMSE_kcal"])
bundle["classification_metrics"] = [{
    "Model": "RandomForest", "OOF_ROC_AUC": round(roc_auc_score(a, p), 3),
    "OOF_PR_AUC": round(average_precision_score(a, p), 3),
    "OOF_F1": round(f1_score(a, p >= 0.45), 3)}]

# 3. Refit on 2012-2025 and save
bundle["regressor"], bundle["classifier"] = ExtraTreesRegressor(n_estimators=300, max_depth=5, min_samples_leaf=2, random_state=42).fit(X, y), forest().fit(X, c)
bundle.update(regressor_name='ExtraTrees')
imp = permutation_importance(bundle["regressor"], X, y, n_repeats=30, random_state=42, scoring="r2")
bundle["feature_importance"] = sorted(
    [{"Feature": f, "Importance_R2_Drop": round(float(m), 4), "Std": round(float(s), 4)}
     for f, m, s in zip(cols, imp.importances_mean, imp.importances_std)],
    key=lambda r: -r["Importance_R2_Drop"])
joblib.dump(bundle, BUNDLE)

print(pd.DataFrame(bundle["regression_metrics"]).to_string(index=False))
print(pd.DataFrame(bundle["classification_metrics"]).to_string(index=False))
print("\nYears with distinct values, per region:")
print(df.groupby("region")[NEW[:2]].nunique())
print("\nRanges (app clips cereal share to 0.05-0.95):")
print(df[NEW].agg(["min", "max"]).round(3))
