"""Feature-based regression models, feature-group ablation and permutation importance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance

from ..evaluation import mae, rmse


def make_regressor(name: str = "hgb", seed: int = 0):
    """Create a regressor. 'hgb' needs no extra dependency."""
    if name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=seed)
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                     random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed, verbose=-1)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, random_state=seed)
    raise ValueError(f"Unknown feature model '{name}'")


def fit_model(X: pd.DataFrame, y: pd.Series, name: str = "hgb", seed: int = 0):
    model = make_regressor(name, seed)
    model.fit(X, y)
    return model


def feature_group_ablation(X: pd.DataFrame, y: pd.Series, groups: dict, n_val: int,
                           name: str = "hgb", seed: int = 0) -> pd.DataFrame:
    """Compare feature-group sets on a *validation* block (never the test set).

    Experiments: cumulative addition of groups, and drop-one-group from the full set.
    The model is trained on everything before the last ``n_val`` rows.
    """
    X_tr, y_tr = X.iloc[:-n_val], y.iloc[:-n_val]
    X_va, y_va = X.iloc[-n_val:], y.iloc[-n_val:]
    order = list(groups)
    rows = []

    def run(label, cols):
        m = fit_model(X_tr[cols], y_tr, name, seed)
        p = m.predict(X_va[cols])
        rows.append({"experiment": label, "n_features": len(cols),
                     "val_MAE": mae(y_va, p), "val_RMSE": rmse(y_va, p)})

    cols = []
    for i, g in enumerate(order):
        cols = cols + groups[g]
        label = "cumulative: " + " + ".join(order[: i + 1])
        run(label, cols)
    all_cols = [c for g in order for c in groups[g]]
    for g in order:
        if len(order) > 1:
            run(f"drop {g}", [c for c in all_cols if c not in groups[g]])
    return pd.DataFrame(rows)


def group_permutation_importance(model, X_val: pd.DataFrame, y_val: pd.Series, groups: dict,
                                 n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Increase in validation RMSE when a whole feature group is shuffled jointly."""
    rng = np.random.default_rng(seed)
    base = rmse(y_val, model.predict(X_val))
    rows = []
    for g, cols in groups.items():
        deltas = []
        for _ in range(n_repeats):
            Xp = X_val.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            deltas.append(rmse(y_val, model.predict(Xp)) - base)
        rows.append({"group": g, "delta_RMSE_mean": float(np.mean(deltas)),
                     "delta_RMSE_std": float(np.std(deltas))})
    return pd.DataFrame(rows).sort_values("delta_RMSE_mean", ascending=False).reset_index(drop=True)


def feature_permutation_importance(model, X_val, y_val, n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    r = permutation_importance(model, X_val, y_val, n_repeats=n_repeats, random_state=seed,
                               scoring="neg_root_mean_squared_error")
    return (pd.DataFrame({"feature": X_val.columns, "importance": r.importances_mean,
                          "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))
