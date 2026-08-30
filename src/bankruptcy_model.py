from __future__ import annotations

import os
import sys

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.base import clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from constants import (
    ADD_ALTMAN_FEATURE,
    ADD_KMEANS_FEATURES,
    ADD_LAG2_FEATURES,
    ADD_PEER_RELATIVE_FEATURES,
    ADD_TREE_ENSEMBLE,
    AE_BATCH_SIZE,
    AE_BOTTLENECK,
    AE_EPOCHS,
    AE_HIDDEN,
    AE_LIQUIDITY_FEATURES,
    AE_LR,
    AE_MAX_TRAIN_ROWS,
    AE_PROFITABILITY_FEATURES,
    AE_SCORE_MODES,
    AE_SOLVENCY_FEATURES,
    AE_WEIGHT_DEFAULT,
    AE_WEIGHT_LIQUIDITY,
    AE_WEIGHT_PROFIT,
    AE_WEIGHT_SOLVENCY,
    ALTMAN_COEFFS,
    ALTMAN_CUTOFF,
    ALTMAN_RATIO_COLS,
    APPLY_TRAIN_WINSOR,
    CAT_FEATURE_COLS,
    CV_FOLDS,
    DENOISING_NOISE_STD,
    DROP_ZERO_POSITIVE_YEARS,
    EXCLUDE_FINANCIAL_SECTOR,
    FEATURE_DTYPE,
    FEATURE_IMPORTANCE_TOP_N,
    FLAG_COLS,
    GROUP_COL,
    HORIZONS,
    KMEANS_FEATURE_SAMPLE,
    KMEANS_N_CLUSTERS,
    LR_N_ITER,
    MISSING_INDICATOR_THRESHOLD,
    N_JOBS,
    N_OUTER_SPLITS,
    NON_FEATURE_COLS,
    PANEL_CORE_RATIOS,
    PEER_STATS_TRAIN_ONLY,
    PRECISION_AT_K,
    PRIMARY_HORIZON,
    PROJECT_ROOT,
    RANDOM_STATE,
    RF_MAX_DEPTH,
    RF_N_ESTIMATORS,
    RF_N_ITER,
    RUN_FLAG_ABLATION,
    SECTOR_COL,
    SUMMARY_DIR,
    TABPFN_MAJORITY_POOL,
    TABPFN_MAX_CONTEXT_ROWS,
    TABPFN_MAX_FEATURES,
    TARGET_COL,
    TEST_SIZE,
    THRESHOLD_PERCENTILE_START,
    THRESHOLD_PERCENTILE_STEP,
    THRESHOLD_PERCENTILE_STOP,
    TREE_N_JOBS,
    TUNE_MAX_ROWS,
    USE_TIME_FORWARD_SPLIT,
    VAL_FRACTION_OF_TRAIN,
    WINSOR_LOWER_Q,
    WINSOR_UPPER_Q,
    XGB_EARLY_STOPPING_ROUNDS,
    XGB_LEARNING_RATE,
    XGB_MAX_DEPTH,
    XGB_MIN_CHILD_WEIGHT,
    XGB_N_ESTIMATORS,
    XGB_N_ITER,
    XGB_REG_LAMBDA,
    YEAR_COL,
    ablation_comparison_path,
    ae_score_comparison_path,
    cleaned_data_path,
    combined_model_comparison_path,
    free_memory,
    horizon_label,
    horizon_role,
    model_comparison_path,
    model_plot_dir,
    out_dir,
    precision_at_k_path,
)

try:
    from tabpfn import TabPFNClassifier

    _HAS_TABPFN = True
except ImportError:
    TabPFNClassifier = None
    _HAS_TABPFN = False

def setup_environment(output_dir: str, plot_dir: str) -> None:
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    torch.manual_seed(RANDOM_STATE)

    try:
        torch.set_num_threads(max(1, TREE_N_JOBS))
    except Exception:
        pass
    open(os.path.join(output_dir, "best_hyperparameters.txt"), "w", encoding="utf-8").close()

def drop_zero_positive_years(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:

    if not DROP_ZERO_POSITIVE_YEARS:
        return df
    if YEAR_COL not in df.columns or target_col not in df.columns:
        print(
            f"  skip zero-positive year filter: need columns "
            f"'{YEAR_COL}' and '{target_col}'"
        )
        return df

    by_year = df.groupby(YEAR_COL, sort=True)[target_col].agg(["sum", "size"])
    by_year.columns = ["n_distressed", "n_rows"]
    usable = by_year.index[by_year["n_distressed"] > 0]
    dropped = by_year.index[by_year["n_distressed"] <= 0]

    if len(dropped) == 0:
        print("  zero-positive year filter: no years dropped (all years have ≥1 positive)")
        return df

    n_before = len(df)
    pos_before = int(df[target_col].sum())
    df_out = df.loc[df[YEAR_COL].isin(usable)].reset_index(drop=True)
    n_after = len(df_out)
    pos_after = int(df_out[target_col].sum())

    print("  zero-positive year filter (modeling only):")
    for y in dropped:
        row = by_year.loc[y]
        print(
            f"    drop year={int(y)}: rows={int(row['n_rows']):,}, "
            f"distressed={int(row['n_distressed'])}"
        )
    print(
        f"    kept years={sorted(int(y) for y in usable)} "
        f"({int(usable.min())}–{int(usable.max())})"
    )
    print(
        f"    rows {n_before:,} → {n_after:,} "
        f"(removed {n_before - n_after:,}, "
        f"{(n_before - n_after) / max(n_before, 1) * 100:.1f}%)"
    )
    print(f"    positives {pos_before:,} → {pos_after:,}")
    if pos_after == 0:
        raise ValueError(
            "After dropping zero-positive years, no positive labels remain. "
            "Check TARGET_COL / year column."
        )

    df_out.attrs["zero_positive_years_dropped"] = [int(y) for y in dropped]
    df_out.attrs["modeling_years_kept"] = [int(y) for y in usable]
    return df_out

def _safe_feat_name(col: str) -> str:
    return (
        str(col)
        .replace("/", "_")
        .replace(" ", "_")
        .replace("*", "x")
        .replace("-", "_")
        .replace("+", "plus")
    )

def engineer_panel_and_missing_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    n0 = df.shape[1]

    numeric_cols = [
        c
        for c in df.select_dtypes(include="number").columns
        if c not in (TARGET_COL,) and not str(c).startswith("miss__")
    ]
    if numeric_cols:
        miss_rate = df[numeric_cols].isna().mean()
        sparse = miss_rate[miss_rate >= MISSING_INDICATOR_THRESHOLD].index.tolist()
        for c in sparse:
            df[f"miss__{_safe_feat_name(c)}"] = df[c].isna().astype(np.int8)
        print(
            f"  engineered missing indicators: {len(sparse)} cols "
            f"(threshold>={MISSING_INDICATOR_THRESHOLD:.0%})"
        )

    if GROUP_COL in df.columns and YEAR_COL in df.columns:
        df.sort_values([GROUP_COL, YEAR_COL], inplace=True)
        g = df.groupby(GROUP_COL, sort=False)
        df["n_prior_years"] = g.cumcount().astype(np.int16)
        df["has_prior_year"] = (df["n_prior_years"] > 0).astype(np.int8)

        added_lag, added_yoy, added_lag2 = 0, 0, 0
        for col in PANEL_CORE_RATIOS:
            if col not in df.columns:
                continue
            lag1 = g[col].shift(1)
            df[f"{col}__lag1"] = lag1.astype(FEATURE_DTYPE, errors="ignore")
            df[f"{col}__yoy"] = (df[col] - lag1).astype(FEATURE_DTYPE, errors="ignore")
            added_lag += 1
            added_yoy += 1
            if ADD_LAG2_FEATURES:
                lag2 = g[col].shift(2)
                df[f"{col}__lag2"] = lag2.astype(FEATURE_DTYPE, errors="ignore")
                df[f"{col}__d2y"] = (df[col] - lag2).astype(FEATURE_DTYPE, errors="ignore")
                added_lag2 += 1
        msg = (
            f"  engineered panel features: {added_lag} lag1 + {added_yoy} yoy"
        )
        if ADD_LAG2_FEATURES:
            msg += f" + {added_lag2} lag2 + {added_lag2} d2y"
        msg += "; has_prior_year / n_prior_years added"
        print(msg)
    else:
        print("  skip panel lags: need company + year columns")

    if ADD_PEER_RELATIVE_FEATURES and PEER_STATS_TRAIN_ONLY:
        print(
            "  peer-relative features deferred until after split "
            "(train-only sector-year stats)"
        )
    elif ADD_PEER_RELATIVE_FEATURES and YEAR_COL in df.columns:
        peer_key = SECTOR_COL if SECTOR_COL in df.columns else None
        if peer_key is None and "country" in df.columns:
            peer_key = "country"
        if peer_key is not None:
            keys = [peer_key, YEAR_COL]
            n_peer = 0
            for col in PANEL_CORE_RATIOS:
                if col not in df.columns:
                    continue
                med = df.groupby(keys, sort=False)[col].transform("median")
                std = df.groupby(keys, sort=False)[col].transform("std")
                std = std.replace(0.0, np.nan)
                resid = (df[col] - med).astype(FEATURE_DTYPE, errors="ignore")
                z = (resid / std).astype(FEATURE_DTYPE, errors="ignore")
                df[f"{col}__peer_resid"] = resid
                df[f"{col}__peer_z"] = z
                n_peer += 1
            print(
                f"  engineered peer-relative features (full-sample): {n_peer} ratios × "
                f"(resid + z) vs {peer_key}+{YEAR_COL}"
            )
        else:
            print("  skip peer-relative: need sector or country + year")

    if ADD_ALTMAN_FEATURE and all(c in df.columns for c in ALTMAN_RATIO_COLS):
        z = np.zeros(len(df), dtype=np.float64)
        for coef, col in zip(ALTMAN_COEFFS, ALTMAN_RATIO_COLS):
            z += coef * df[col].to_numpy(dtype=np.float64, copy=False)
        df["altman_z"] = z.astype(FEATURE_DTYPE, copy=False)
        df["altman_z_below_cutoff"] = (z < ALTMAN_CUTOFF).astype(np.int8)
        print("  engineered Altman Z composite + below-cutoff flag")

    print(f"  feature engineering: columns {n0} → {df.shape[1]}")
    return df

def load_cleaned_data(path: str, output_dir: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path, engine="pyarrow")
    if EXCLUDE_FINANCIAL_SECTOR and "is_financial_sector" in df.columns:
        df = df.loc[~df["is_financial_sector"]].reset_index(drop=True)
    df = drop_zero_positive_years(df)
    if output_dir and DROP_ZERO_POSITIVE_YEARS and YEAR_COL in df.columns:
        note_path = os.path.join(output_dir, "modeling_year_filter.txt")
        dropped = df.attrs.get("zero_positive_years_dropped", [])
        kept = df.attrs.get("modeling_years_kept", [])
        with open(note_path, "w", encoding="utf-8") as f:
            f.write("Modeling year filter (DROP_ZERO_POSITIVE_YEARS)\n")
            f.write("EDA is unchanged; only supervised modeling uses this filter.\n")
            f.write(f"Dropped years (0 distress labels): {dropped}\n")
            f.write(f"Kept years: {kept}\n")
            f.write(f"Rows after filter: {len(df):,}\n")
            f.write(f"Positives after filter: {int(df[TARGET_COL].sum()):,}\n")
            f.write(f"USE_TIME_FORWARD_SPLIT={USE_TIME_FORWARD_SPLIT}\n")
            f.write(f"PEER_STATS_TRAIN_ONLY={PEER_STATS_TRAIN_ONLY}\n")
        print(f"  year-filter note: {note_path}")
    print("Engineering panel / missing / Altman features...")
    df = engineer_panel_and_missing_features(df)
    return df

def _build_row_meta(df: pd.DataFrame) -> pd.DataFrame:
    meta = pd.DataFrame(index=df.index)
    if YEAR_COL in df.columns:
        meta[YEAR_COL] = df[YEAR_COL].to_numpy()
    if SECTOR_COL in df.columns:
        meta[SECTOR_COL] = df[SECTOR_COL].to_numpy()
    if "country" in df.columns:
        meta["country"] = df["country"].to_numpy()
    return meta.reset_index(drop=True)

def build_feature_matrix(df: pd.DataFrame, drop_flag_cols: bool = False):
    cat_cols = [c for c in CAT_FEATURE_COLS if c in df.columns]
    drop_extra = set(FLAG_COLS) if drop_flag_cols else set()

    y = df[TARGET_COL].to_numpy(dtype=np.int8, copy=True)
    if GROUP_COL in df.columns:
        groups = df[GROUP_COL].to_numpy(copy=True)
    else:
        groups = np.arange(len(df), dtype=np.int64)

    meta = _build_row_meta(df)
    exclude = set(NON_FEATURE_COLS) | drop_extra

    if cat_cols:
        dummies = pd.get_dummies(df[cat_cols], columns=cat_cols, drop_first=True, dtype=np.uint8)
        base_drop = list(cat_cols) + [c for c in exclude if c in df.columns]
        base = df.drop(columns=base_drop, errors="ignore")
        num_cols = [
            c
            for c in base.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(base[c])
        ]
        X = pd.concat([base[num_cols], dummies], axis=1)
        del base, dummies
    else:
        feature_cols = [
            c
            for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
        ]
        X = df[feature_cols].copy()

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.astype(FEATURE_DTYPE)
    feature_cols = X.columns.tolist()
    if drop_flag_cols:
        print(
            f"  Ablation: dropped flag cols present in data → "
            f"{[c for c in FLAG_COLS if c in df.columns]}"
        )
    free_memory()
    return X, y, groups, feature_cols, meta

class TrainOnlyPreprocessor:

    def __init__(self, winsor: bool = APPLY_TRAIN_WINSOR):
        self.winsor = winsor
        self.medians_ = None
        self.lo_ = None
        self.hi_ = None
        self.columns_ = None

    def fit(self, X: pd.DataFrame):
        self.columns_ = list(X.columns)
        self.medians_ = X.median(numeric_only=True)
        if self.winsor and len(X):
            arr = X.to_numpy(dtype=np.float64, copy=False)
            self.lo_ = np.nanquantile(arr, WINSOR_LOWER_Q, axis=0)
            self.hi_ = np.nanquantile(arr, WINSOR_UPPER_Q, axis=0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=self.columns_)
        out = X.fillna(self.medians_)
        if self.winsor and self.lo_ is not None:
            arr = out.to_numpy(dtype=np.float64, copy=True)
            np.clip(arr, self.lo_, self.hi_, out=arr)
            out = pd.DataFrame(arr, columns=self.columns_, index=X.index)
        return out.astype(FEATURE_DTYPE)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

def add_kmeans_distance_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    n_clusters: int = KMEANS_N_CLUSTERS,
    sample_rows: int = KMEANS_FEATURE_SAMPLE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if not ADD_KMEANS_FEATURES:
        return X_train, X_test

    pre = TrainOnlyPreprocessor()
    Xtr_p = pre.fit_transform(X_train)
    Xte_p = pre.transform(X_test)

    n = len(Xtr_p)
    if n > sample_rows:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(n, size=sample_rows, replace=False)
        fit_X = Xtr_p.iloc[idx].to_numpy(dtype=np.float32, copy=False)
    else:
        fit_X = Xtr_p.to_numpy(dtype=np.float32, copy=False)

    k = int(min(n_clusters, max(2, len(fit_X) // 50)))
    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=3,
        batch_size=2048,
        max_iter=50,
    )
    km.fit(fit_X)

    d_tr = km.transform(Xtr_p.to_numpy(dtype=np.float32, copy=False))
    d_te = km.transform(Xte_p.to_numpy(dtype=np.float32, copy=False))

    cols = {f"kmeans_dist_{i}": d_tr[:, i] for i in range(k)}
    cols["kmeans_min_dist"] = d_tr.min(axis=1)
    cols["kmeans_cluster"] = km.predict(Xtr_p.to_numpy(dtype=np.float32, copy=False)).astype(
        np.float32
    )
    X_train_out = pd.concat(
        [X_train.reset_index(drop=True), pd.DataFrame(cols).astype(FEATURE_DTYPE)],
        axis=1,
    )

    cols_te = {f"kmeans_dist_{i}": d_te[:, i] for i in range(k)}
    cols_te["kmeans_min_dist"] = d_te.min(axis=1)
    cols_te["kmeans_cluster"] = km.predict(
        Xte_p.to_numpy(dtype=np.float32, copy=False)
    ).astype(np.float32)
    X_test_out = pd.concat(
        [X_test.reset_index(drop=True), pd.DataFrame(cols_te).astype(FEATURE_DTYPE)],
        axis=1,
    )

    print(f"  kmeans features: k={k}, added {k + 2} cols (dists + min_dist + cluster)")
    del pre, Xtr_p, Xte_p, km, d_tr, d_te
    free_memory()
    return X_train_out, X_test_out

def _peer_key_from_meta(meta: pd.DataFrame) -> str | None:
    if SECTOR_COL in meta.columns:
        return SECTOR_COL
    if "country" in meta.columns:
        return "country"
    return None

def add_peer_relative_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    meta_train: pd.DataFrame,
    meta_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not ADD_PEER_RELATIVE_FEATURES:
        return X_train, X_test
    if not PEER_STATS_TRAIN_ONLY:
        return X_train, X_test
    if YEAR_COL not in meta_train.columns or YEAR_COL not in meta_test.columns:
        print("  skip train-only peer features: year missing from meta")
        return X_train, X_test

    peer_key = _peer_key_from_meta(meta_train)
    if peer_key is None or peer_key not in meta_test.columns:
        print("  skip train-only peer features: need sector or country in meta")
        return X_train, X_test

    ratio_cols = [c for c in PANEL_CORE_RATIOS if c in X_train.columns and c in X_test.columns]
    if not ratio_cols:
        print("  skip train-only peer features: no core ratios in X")
        return X_train, X_test

    tr_meta = meta_train.reset_index(drop=True)
    te_meta = meta_test.reset_index(drop=True)
    X_tr = X_train.reset_index(drop=True)
    X_te = X_test.reset_index(drop=True)

    tr_keys = pd.DataFrame(
        {peer_key: tr_meta[peer_key].to_numpy(), YEAR_COL: tr_meta[YEAR_COL].to_numpy()}
    )
    te_keys = pd.DataFrame(
        {peer_key: te_meta[peer_key].to_numpy(), YEAR_COL: te_meta[YEAR_COL].to_numpy()}
    )

    peer_tr = {}
    peer_te = {}
    for col in ratio_cols:
        tmp = tr_keys.copy()
        tmp["_v"] = X_tr[col].to_numpy()
        stats = tmp.groupby([peer_key, YEAR_COL], sort=False)["_v"].agg(["median", "std"])
        stats = stats.rename(columns={"median": "_med", "std": "_std"})
        stats["_std"] = stats["_std"].replace(0.0, np.nan)

        year_stats = tmp.groupby(YEAR_COL, sort=False)["_v"].agg(["median", "std"])
        year_stats = year_stats.rename(columns={"median": "_ymed", "std": "_ystd"})
        year_stats["_ystd"] = year_stats["_ystd"].replace(0.0, np.nan)
        global_med = float(np.nanmedian(tmp["_v"].to_numpy()))
        global_std = float(np.nanstd(tmp["_v"].to_numpy()))
        if not np.isfinite(global_std) or global_std == 0.0:
            global_std = np.nan

        def _map_stats(keys_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            m = keys_df.merge(
                stats.reset_index(), on=[peer_key, YEAR_COL], how="left"
            )
            m = m.merge(year_stats.reset_index(), on=YEAR_COL, how="left")
            med = m["_med"].to_numpy(dtype=np.float64)
            std = m["_std"].to_numpy(dtype=np.float64)
            ymed = m["_ymed"].to_numpy(dtype=np.float64)
            ystd = m["_ystd"].to_numpy(dtype=np.float64)
            med = np.where(np.isfinite(med), med, ymed)
            std = np.where(np.isfinite(std), std, ystd)
            med = np.where(np.isfinite(med), med, global_med)
            std = np.where(np.isfinite(std), std, global_std)
            return med, std

        med_tr, std_tr = _map_stats(tr_keys)
        med_te, std_te = _map_stats(te_keys)
        v_tr = X_tr[col].to_numpy(dtype=np.float64)
        v_te = X_te[col].to_numpy(dtype=np.float64)
        resid_tr = (v_tr - med_tr).astype(np.float32)
        resid_te = (v_te - med_te).astype(np.float32)
        z_tr = (resid_tr / std_tr).astype(np.float32)
        z_te = (resid_te / std_te).astype(np.float32)
        peer_tr[f"{col}__peer_resid"] = resid_tr
        peer_tr[f"{col}__peer_z"] = z_tr
        peer_te[f"{col}__peer_resid"] = resid_te
        peer_te[f"{col}__peer_z"] = z_te

    X_train_out = pd.concat([X_tr, pd.DataFrame(peer_tr)], axis=1)
    X_test_out = pd.concat([X_te, pd.DataFrame(peer_te)], axis=1)
    print(
        f"  train-only peer features: {len(ratio_cols)} ratios × (resid + z) "
        f"vs {peer_key}+{YEAR_COL} (fallback: year then global train)"
    )
    free_memory()
    return X_train_out, X_test_out

def group_split_indices(groups, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dummy = np.zeros(len(groups), dtype=np.int8)
    train_idx, test_idx = next(splitter.split(dummy, groups=groups))
    return train_idx, test_idx

def time_forward_holdout_indices(years, test_size=TEST_SIZE):
    years = np.asarray(years)
    n = len(years)
    if n == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    uniq = np.sort(np.unique(years))
    if len(uniq) < 2:
        order = np.argsort(years, kind="mergesort")
        n_test = max(1, int(round(n * test_size)))
        n_test = min(n_test, n - 1) if n > 1 else n
        test_idx = np.sort(order[-n_test:])
        train_idx = np.sort(order[:-n_test]) if n_test < n else np.array([], dtype=np.int64)
        return train_idx.astype(np.int64), test_idx.astype(np.int64)

    target = max(1, int(round(n * float(test_size))))
    cum = 0
    cut = len(uniq) - 1
    for i in range(len(uniq) - 1, 0, -1):
        cum += int(np.sum(years == uniq[i]))
        cut = i
        if cum >= target:
            break
    test_years = set(uniq[cut:].tolist())
    test_mask = np.isin(years, list(test_years))
    train_idx = np.flatnonzero(~test_mask).astype(np.int64)
    test_idx = np.flatnonzero(test_mask).astype(np.int64)
    if len(train_idx) == 0 or len(test_idx) == 0:
        order = np.argsort(years, kind="mergesort")
        n_test = max(1, min(n - 1, int(round(n * test_size))))
        return order[:-n_test].astype(np.int64), order[-n_test:].astype(np.int64)
    return train_idx, test_idx

def time_forward_stability_folds(years, n_folds: int = N_OUTER_SPLITS):
    years = np.asarray(years)
    uniq = np.sort(np.unique(years))
    if len(uniq) < 2:
        return []
    n_folds = int(min(n_folds, max(1, len(uniq) - 1)))
    folds = []
    for ty in uniq[-n_folds:]:
        train_idx = np.flatnonzero(years < ty).astype(np.int64)
        test_idx = np.flatnonzero(years == ty).astype(np.int64)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        folds.append((train_idx, test_idx))
    return folds

class ExpandingYearSplit:
    def __init__(self, years, n_splits: int = 3):
        self.years = np.asarray(years)
        self.n_splits = int(n_splits)
        self._folds = time_forward_stability_folds(self.years, n_folds=self.n_splits)

    def get_n_splits(self, X=None, y=None, groups=None):
        return max(1, len(self._folds))

    def split(self, X, y=None, groups=None):
        if not self._folds:
            n = len(self.years)
            cut = max(1, int(n * 0.8))
            yield np.arange(cut), np.arange(cut, n)
            return
        for tr, te in self._folds:
            yield tr, te

def split_indices(groups, years=None, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    if USE_TIME_FORWARD_SPLIT and years is not None:
        return time_forward_holdout_indices(years, test_size=test_size)
    return group_split_indices(groups, test_size=test_size, random_state=random_state)

def describe_split(years, train_idx, test_idx, tag: str = "split") -> None:
    years = np.asarray(years)
    tr_y = years[train_idx]
    te_y = years[test_idx]
    tr_u = np.sort(np.unique(tr_y)) if len(tr_y) else []
    te_u = np.sort(np.unique(te_y)) if len(te_y) else []
    mode = "time-forward" if USE_TIME_FORWARD_SPLIT else "company-grouped"
    print(
        f"  {tag} [{mode}]: train={len(train_idx):,} test={len(test_idx):,} | "
        f"train_years={list(map(int, tr_u)) if len(tr_u) else []} "
        f"test_years={list(map(int, te_u)) if len(te_u) else []}"
    )

def apply_split_features(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    meta_tr: pd.DataFrame,
    meta_te: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_tr, X_te = add_peer_relative_features(X_tr, X_te, meta_tr, meta_te)
    X_tr, X_te = add_kmeans_distance_features(X_tr, X_te, random_state=random_state)
    return X_tr, X_te

def _take(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]

def _take_meta(meta: pd.DataFrame, idx) -> pd.DataFrame:
    return meta.iloc[idx].reset_index(drop=True)

def precision_recall_at_k(y_true, scores, k: int) -> tuple[float, float]:

    y_true = np.asarray(y_true).astype(np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    k_eff = min(int(k), n)

    top_idx = np.argpartition(-scores, k_eff - 1)[:k_eff]
    hits = int(y_true[top_idx].sum())
    precision = hits / k_eff
    n_pos = int(y_true.sum())
    recall = hits / n_pos if n_pos > 0 else 0.0
    return float(precision), float(recall)

def evaluate_predictions(y_true, y_pred, y_score, model_name: str) -> dict:
    y_true = np.asarray(y_true)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    row = {
        "model": model_name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score) if n_pos > 0 and n_neg > 0 else float("nan"),
        "pr_auc": average_precision_score(y_true, y_score) if n_pos > 0 else float("nan"),
    }
    for k in PRECISION_AT_K:
        p_at_k, r_at_k = precision_recall_at_k(y_true, y_score, k)
        row[f"precision_at_{k}"] = p_at_k
        row[f"recall_at_{k}"] = r_at_k
    return row

def find_best_threshold(y_true, scores) -> float:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    best_f1, best_thresh = -1.0, float(np.median(scores))
    percentiles = np.arange(
        THRESHOLD_PERCENTILE_START,
        THRESHOLD_PERCENTILE_STOP,
        THRESHOLD_PERCENTILE_STEP,
    )
    for t in np.unique(np.percentile(scores, percentiles)):
        preds = (scores >= t).astype(np.int8)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, float(t)
    return best_thresh

def _is_xgb_model(model) -> bool:
    return isinstance(model, xgb.XGBClassifier)

def _fit_xgb_with_early_stop(model, X_fit, y_fit, X_val, y_val):
    try:
        model.set_params(
            early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
            eval_metric="aucpr",
        )
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    except TypeError:
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
            verbose=False,
        )
    return model

def _xgb_best_n_estimators(model) -> int | None:
    bi = getattr(model, "best_iteration", None)
    if bi is None:
        bi = getattr(model, "best_ntree_limit", None)
        if bi is not None:
            return int(bi)
        return None
    return int(bi) + 1

def _refit_on_full_train(model, X_train_p, y_train, n_estimators_override=None):
    m = clone(model)
    if _is_xgb_model(m):
        params = {"eval_metric": "aucpr"}
        if n_estimators_override is not None:
            params["n_estimators"] = int(n_estimators_override)
        m.set_params(**params)
        try:
            m.set_params(early_stopping_rounds=None)
        except Exception:
            pass
        m.fit(X_train_p, y_train)
    else:
        m.fit(X_train_p, y_train)
    return m

def _rank_scores(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, num=len(s), endpoint=True)
    return ranks

def fit_predict_with_threshold(
    model, X_train, y_train, groups_train, X_test, years_train=None
):
    fit_idx, val_idx = split_indices(
        groups_train,
        years=years_train,
        test_size=VAL_FRACTION_OF_TRAIN,
        random_state=RANDOM_STATE,
    )
    X_fit, X_val = _take(X_train, fit_idx), _take(X_train, val_idx)
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]

    pre_es = TrainOnlyPreprocessor()
    X_fit_p = pre_es.fit_transform(X_fit)
    X_val_p = pre_es.transform(X_val)

    if _is_xgb_model(model):
        _fit_xgb_with_early_stop(model, X_fit_p, y_fit, X_val_p, y_val)
        n_trees = _xgb_best_n_estimators(model)
    else:
        model.fit(X_fit_p, y_fit)
        n_trees = None

    val_scores = model.predict_proba(X_val_p)[:, 1]
    threshold = find_best_threshold(y_val, val_scores)

    pre_full = TrainOnlyPreprocessor()
    X_train_p = pre_full.fit_transform(X_train)
    X_test_p = pre_full.transform(X_test)
    final = _refit_on_full_train(model, X_train_p, y_train, n_estimators_override=n_trees)
    try:
        object.__setattr__(model, "_Booster", getattr(final, "get_booster")())
    except Exception:
        pass

    test_scores = final.predict_proba(X_test_p)[:, 1]

    pos_rate = float(np.mean(val_scores >= threshold))
    if 0.0 < pos_rate < 1.0:
        test_threshold = float(np.quantile(test_scores, 1.0 - pos_rate))
    else:
        test_threshold = threshold
    y_pred = (test_scores >= test_threshold).astype(np.int8)
    return y_pred, test_scores

def fit_predict_tree_ensemble(
    xgb_model,
    rf_model,
    X_train,
    y_train,
    groups_train,
    X_test,
    years_train=None,
):
    fit_idx, val_idx = split_indices(
        groups_train,
        years=years_train,
        test_size=VAL_FRACTION_OF_TRAIN,
        random_state=RANDOM_STATE,
    )
    X_fit, X_val = _take(X_train, fit_idx), _take(X_train, val_idx)
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]

    pre_es = TrainOnlyPreprocessor()
    X_fit_p = pre_es.fit_transform(X_fit)
    X_val_p = pre_es.transform(X_val)

    xgb_m = clone(xgb_model)
    rf_m = clone(rf_model)
    _fit_xgb_with_early_stop(xgb_m, X_fit_p, y_fit, X_val_p, y_val)
    n_trees = _xgb_best_n_estimators(xgb_m)
    rf_m.fit(X_fit_p, y_fit)

    vx = xgb_m.predict_proba(X_val_p)[:, 1]
    vr = rf_m.predict_proba(X_val_p)[:, 1]
    vx_r = _rank_scores(vx)
    vr_r = _rank_scores(vr)

    best_w, best_mode, best_pr = 0.6, "proba", -1.0
    for mode in ("proba", "rank"):
        a, b = (vx, vr) if mode == "proba" else (vx_r, vr_r)
        for w in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            s = w * a + (1.0 - w) * b
            pr = average_precision_score(y_val, s) if int(y_val.sum()) > 0 else 0.0
            if pr > best_pr:
                best_pr, best_w, best_mode = pr, w, mode

    pre_full = TrainOnlyPreprocessor()
    X_train_p = pre_full.fit_transform(X_train)
    X_test_p = pre_full.transform(X_test)
    xgb_f = _refit_on_full_train(xgb_m, X_train_p, y_train, n_estimators_override=n_trees)
    rf_f = _refit_on_full_train(rf_m, X_train_p, y_train)

    tx = xgb_f.predict_proba(X_test_p)[:, 1]
    tr = rf_f.predict_proba(X_test_p)[:, 1]
    if best_mode == "rank":
        test_scores = best_w * _rank_scores(tx) + (1.0 - best_w) * _rank_scores(tr)
        val_blend = best_w * vx_r + (1.0 - best_w) * vr_r
    else:
        test_scores = best_w * tx + (1.0 - best_w) * tr
        val_blend = best_w * vx + (1.0 - best_w) * vr

    threshold = find_best_threshold(y_val, val_blend)
    y_pred = (test_scores >= threshold).astype(np.int8)
    print(f"  ensemble: mode={best_mode} w_xgb={best_w:.2f} val_PR-AUC={best_pr:.4f}")
    return y_pred, test_scores

def log_best_params(model_name: str, params, output_dir: str) -> None:
    print(f"{model_name} best hyperparameters: {params}")
    with open(os.path.join(output_dir, "best_hyperparameters.txt"), "a", encoding="utf-8") as f:
        f.write(f"{model_name}: {params}\n")

def _tuning_subsample(
    X, y, groups, years=None, max_rows=TUNE_MAX_ROWS, random_state=RANDOM_STATE
):
    n = len(X)
    if n <= max_rows:
        return X, y, groups, years

    rng = np.random.RandomState(random_state)
    if USE_TIME_FORWARD_SPLIT and years is not None:
        years = np.asarray(years)
        order = np.argsort(years, kind="mergesort")
        take_n = min(max_rows, n)
        idx = np.sort(order[-take_n:])
        print(
            f"  Tuning subsample (time-forward recent): {len(idx):,} / {n:,} rows "
            f"years={int(years[idx].min())}-{int(years[idx].max())}"
        )
        y_out = years[idx] if years is not None else None
        return _take(X, idx), y[idx], groups[idx], y_out

    uniq, inverse = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(uniq))
    chosen = []
    rows = 0
    counts = np.bincount(inverse)
    for gi in order:
        c = int(counts[gi])
        if rows + c > max_rows and rows > 0:
            continue
        chosen.append(uniq[gi])
        rows += c
        if rows >= max_rows:
            break
    chosen_set = set(chosen)
    mask = np.fromiter((g in chosen_set for g in groups), dtype=bool, count=n)
    idx = np.flatnonzero(mask)
    print(f"  Tuning subsample: {len(idx):,} / {n:,} rows ({len(chosen):,} companies)")
    y_out = years[idx] if years is not None else None
    return _take(X, idx), y[idx], groups[idx], y_out

def _make_cv(groups, years=None, n_splits: int = CV_FOLDS):
    n_splits = min(int(n_splits), 3)
    if USE_TIME_FORWARD_SPLIT and years is not None:
        cv = ExpandingYearSplit(years, n_splits=n_splits)
        print(f"  CV: expanding year-forward ({cv.get_n_splits()} folds)")
        return cv
    n_splits = min(n_splits, 3)
    print(f"  CV: GroupKFold ({n_splits} folds)")
    return GroupKFold(n_splits=n_splits)

def altman_zscore_model(X_subset):
    required = list(ALTMAN_RATIO_COLS)
    if any(c not in X_subset.columns for c in required):
        return None

    Xs = X_subset[required].astype(np.float64)
    Xs = Xs.fillna(Xs.median())
    z = sum(coef * Xs[col].to_numpy() for coef, col in zip(ALTMAN_COEFFS, required))
    y_pred = (z < ALTMAN_CUTOFF).astype(np.int8)
    y_score = -z
    return y_pred, y_score

def run_altman(X_train, y_train, groups_train, X_test):
    return altman_zscore_model(X_test)

def tune_logistic_regression(
    X_train, y_train, groups_train, output_dir: str, years_train=None
):
    Xs, ys, gs, yrs = _tuning_subsample(
        X_train, y_train, groups_train, years=years_train
    )
    pre = TrainOnlyPreprocessor()
    Xs = pre.fit_transform(Xs)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, solver="lbfgs")),
        ]
    )
    param_grid = {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": ["balanced"],
    }
    cv = _make_cv(gs, years=yrs, n_splits=CV_FOLDS)
    search = RandomizedSearchCV(
        pipeline,
        param_grid,
        n_iter=LR_N_ITER,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
    )
    fit_kw = {} if USE_TIME_FORWARD_SPLIT and yrs is not None else {"groups": gs}
    search.fit(Xs, ys, **fit_kw)
    log_best_params("Logistic Regression", search.best_params_, output_dir)
    best = search.best_estimator_
    del search, Xs, ys, gs
    free_memory()
    return best

def tune_random_forest(
    X_train, y_train, groups_train, output_dir: str, years_train=None
):
    Xs, ys, gs, yrs = _tuning_subsample(
        X_train, y_train, groups_train, years=years_train
    )
    pre = TrainOnlyPreprocessor()
    Xs = pre.fit_transform(Xs)
    param_grid = {
        "n_estimators": list(RF_N_ESTIMATORS),
        "max_depth": list(RF_MAX_DEPTH),
        "min_samples_leaf": [5, 20],
        "class_weight": ["balanced_subsample"],
        "max_features": ["sqrt"],
    }
    cv = _make_cv(gs, years=yrs, n_splits=CV_FOLDS)
    search = RandomizedSearchCV(
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=TREE_N_JOBS,
            bootstrap=True,
        ),
        param_grid,
        n_iter=RF_N_ITER,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
    )
    fit_kw = {} if USE_TIME_FORWARD_SPLIT and yrs is not None else {"groups": gs}
    search.fit(Xs, ys, **fit_kw)
    log_best_params("Random Forest", search.best_params_, output_dir)
    best = search.best_estimator_
    best.set_params(n_jobs=TREE_N_JOBS)
    del search, Xs, ys, gs
    free_memory()
    return best

def tune_xgboost(X_train, y_train, groups_train, output_dir: str, years_train=None):
    Xs, ys, gs, yrs = _tuning_subsample(
        X_train, y_train, groups_train, years=years_train
    )
    pre = TrainOnlyPreprocessor()
    Xs = pre.fit_transform(Xs)
    pos_weight = float((ys == 0).sum() / max(int((ys == 1).sum()), 1))
    param_grid = {
        "n_estimators": list(XGB_N_ESTIMATORS),
        "max_depth": list(XGB_MAX_DEPTH),
        "learning_rate": list(XGB_LEARNING_RATE),
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 0.9],
        "min_child_weight": list(XGB_MIN_CHILD_WEIGHT),
        "reg_lambda": list(XGB_REG_LAMBDA),
        "scale_pos_weight": [pos_weight, pos_weight * 0.5, max(pos_weight * 0.25, 1.0)],
        "tree_method": ["hist"],
        "max_bin": [128, 256],
    }
    cv = _make_cv(gs, years=yrs, n_splits=CV_FOLDS)
    search = RandomizedSearchCV(
        xgb.XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="aucpr",
            n_jobs=TREE_N_JOBS,
            verbosity=0,
        ),
        param_grid,
        n_iter=XGB_N_ITER,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
    )
    fit_kw = {} if USE_TIME_FORWARD_SPLIT and yrs is not None else {"groups": gs}
    search.fit(Xs, ys, **fit_kw)
    log_best_params("XGBoost", search.best_params_, output_dir)
    best = search.best_estimator_
    best.set_params(n_jobs=TREE_N_JOBS, eval_metric="aucpr")
    del search, Xs, ys, gs
    free_memory()
    return best

class Autoencoder(nn.Module):
    def __init__(self, input_dim, bottleneck=AE_BOTTLENECK, hidden=AE_HIDDEN):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_autoencoder(X_train_healthy, epochs=AE_EPOCHS, batch_size=AE_BATCH_SIZE, noise_std=0.0):

    n = len(X_train_healthy)
    if n > AE_MAX_TRAIN_ROWS:
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(n, size=AE_MAX_TRAIN_ROWS, replace=False)
        X_train_healthy = X_train_healthy[idx]

    model = Autoencoder(input_dim=X_train_healthy.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=AE_LR)
    loss_fn = nn.MSELoss()

    X_tensor = torch.from_numpy(np.ascontiguousarray(X_train_healthy, dtype=np.float32))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tensor),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            if noise_std > 0:
                noisy = batch + noise_std * torch.randn_like(batch)
            else:
                noisy = batch
            recon = model(noisy)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()

    del X_tensor, loader
    free_memory()
    return model

def _ae_feature_weights(feature_names: list[str]) -> np.ndarray:

    solv = set(AE_SOLVENCY_FEATURES)
    liq = set(AE_LIQUIDITY_FEATURES)
    prof = set(AE_PROFITABILITY_FEATURES)
    w = np.full(len(feature_names), AE_WEIGHT_DEFAULT, dtype=np.float64)
    for i, name in enumerate(feature_names):
        if name in solv:
            w[i] = AE_WEIGHT_SOLVENCY
        elif name in liq:
            w[i] = AE_WEIGHT_LIQUIDITY
        elif name in prof:
            w[i] = AE_WEIGHT_PROFIT
    return w

def _ae_block_indices(feature_names: list[str]) -> dict[str, np.ndarray]:

    name_to_i = {n: i for i, n in enumerate(feature_names)}
    blocks = {
        "solvency": [name_to_i[n] for n in AE_SOLVENCY_FEATURES if n in name_to_i],
        "liquidity": [name_to_i[n] for n in AE_LIQUIDITY_FEATURES if n in name_to_i],
        "profitability": [name_to_i[n] for n in AE_PROFITABILITY_FEATURES if n in name_to_i],
    }
    return {k: np.asarray(v, dtype=np.int64) for k, v in blocks.items() if len(v) > 0}

def ae_score_from_squared_error(
    se: np.ndarray,
    mode: str,
    weights: np.ndarray,
    blocks: dict[str, np.ndarray],
) -> np.ndarray:

    if mode == "mean_mse":
        return se.mean(axis=1).astype(np.float64)

    if mode == "weighted_mse":

        w = weights.reshape(1, -1)
        return (se * w).sum(axis=1) / max(float(weights.sum()), 1e-8)

    if mode == "block_max":
        if not blocks:
            return se.mean(axis=1).astype(np.float64)
        block_scores = []
        for idx in blocks.values():
            block_scores.append(se[:, idx].mean(axis=1))
        return np.vstack(block_scores).max(axis=0).astype(np.float64)

    raise ValueError(f"Unknown AE score mode: {mode!r}. Use one of {AE_SCORE_MODES}")

def autoencoder_squared_errors(model, X, batch_size=AE_BATCH_SIZE) -> np.ndarray:

    model.eval()
    X_np = np.ascontiguousarray(X, dtype=np.float32)
    out = np.empty_like(X_np, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(X_np), batch_size):
            end = min(start + batch_size, len(X_np))
            batch = torch.from_numpy(X_np[start:end])
            recon = model(batch)
            out[start:end] = ((recon - batch) ** 2).cpu().numpy()
    return out

def autoencoder_reconstruction_error(
    model,
    X,
    feature_names: list[str] | None = None,
    score_mode: str = "mean_mse",
    batch_size=AE_BATCH_SIZE,
):

    se = autoencoder_squared_errors(model, X, batch_size=batch_size)
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(se.shape[1])]
    weights = _ae_feature_weights(feature_names)
    blocks = _ae_block_indices(feature_names)
    return ae_score_from_squared_error(se, score_mode, weights, blocks)

def run_autoencoder_pipeline(
    X_train,
    y_train,
    groups_train,
    X_test,
    noise_std=0.0,
    score_mode: str = "mean_mse",
    feature_names: list[str] | None = None,
    years_train=None,
):

    fit_idx, val_idx = split_indices(
        groups_train,
        years=years_train,
        test_size=VAL_FRACTION_OF_TRAIN,
        random_state=RANDOM_STATE,
    )
    X_fit, X_val = _take(X_train, fit_idx), _take(X_train, val_idx)
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]

    if feature_names is None:
        feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None

    pre = TrainOnlyPreprocessor()
    X_fit_p = pre.fit_transform(X_fit)
    X_val_p = pre.transform(X_val)
    X_test_p = pre.transform(X_test)
    if feature_names is None:
        feature_names = list(X_fit_p.columns)

    scaler = StandardScaler()
    X_fit_scaled = scaler.fit_transform(X_fit_p.to_numpy(dtype=np.float32)).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_p.to_numpy(dtype=np.float32)).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_p.to_numpy(dtype=np.float32)).astype(np.float32)

    healthy_mask = y_fit == 0
    model = train_autoencoder(X_fit_scaled[healthy_mask], noise_std=noise_std)

    weights = _ae_feature_weights(feature_names)
    blocks = _ae_block_indices(feature_names)
    n_w = int((weights > AE_WEIGHT_DEFAULT + 1e-9).sum())
    n_b = sum(len(v) for v in blocks.values())
    if score_mode != "mean_mse":
        print(f"    AE score={score_mode}: weighted_cols={n_w}/{len(feature_names)}, block_cols={n_b}")

    val_se = autoencoder_squared_errors(model, X_val_scaled)
    test_se = autoencoder_squared_errors(model, X_test_scaled)
    val_scores = ae_score_from_squared_error(val_se, score_mode, weights, blocks)
    test_scores = ae_score_from_squared_error(test_se, score_mode, weights, blocks)

    threshold = find_best_threshold(y_val, val_scores)
    y_pred = (test_scores >= threshold).astype(np.int8)

    del model, X_fit_scaled, X_val_scaled, X_test_scaled, scaler, pre, val_se, test_se
    free_memory()
    return y_pred, test_scores

def run_autoencoder_all_score_modes(
    X_train,
    y_train,
    groups_train,
    X_test,
    noise_std=0.0,
    modes=AE_SCORE_MODES,
    years_train=None,
):

    fit_idx, val_idx = split_indices(
        groups_train,
        years=years_train,
        test_size=VAL_FRACTION_OF_TRAIN,
        random_state=RANDOM_STATE,
    )
    X_fit, X_val = _take(X_train, fit_idx), _take(X_train, val_idx)
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]
    feature_names = list(X_train.columns)

    pre = TrainOnlyPreprocessor()
    X_fit_p = pre.fit_transform(X_fit)
    X_val_p = pre.transform(X_val)
    X_test_p = pre.transform(X_test)

    scaler = StandardScaler()
    X_fit_scaled = scaler.fit_transform(X_fit_p.to_numpy(dtype=np.float32)).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_p.to_numpy(dtype=np.float32)).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_p.to_numpy(dtype=np.float32)).astype(np.float32)

    healthy_mask = y_fit == 0
    model = train_autoencoder(X_fit_scaled[healthy_mask], noise_std=noise_std)

    weights = _ae_feature_weights(feature_names)
    blocks = _ae_block_indices(feature_names)
    print(
        f"    AE multi-score: modes={list(modes)}, "
        f"weighted_cols={(weights > AE_WEIGHT_DEFAULT).sum()}/{len(feature_names)}, "
        f"blocks={{ {', '.join(f'{k}:{len(v)}' for k, v in blocks.items())} }}"
    )

    val_se = autoencoder_squared_errors(model, X_val_scaled)
    test_se = autoencoder_squared_errors(model, X_test_scaled)

    results = {}
    for mode in modes:
        val_scores = ae_score_from_squared_error(val_se, mode, weights, blocks)
        test_scores = ae_score_from_squared_error(test_se, mode, weights, blocks)
        threshold = find_best_threshold(y_val, val_scores)
        y_pred = (test_scores >= threshold).astype(np.int8)
        results[mode] = (y_pred, test_scores)

    del model, X_fit_scaled, X_val_scaled, X_test_scaled, scaler, pre, val_se, test_se
    free_memory()
    return results

def select_top_features_by_correlation(X, y, max_features):
    if X.shape[1] <= max_features:
        return X.columns.tolist()

    n = len(X)
    if n > 80_000:
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(n, size=80_000, replace=False)
        corr = X.iloc[idx].corrwith(pd.Series(y[idx], index=X.iloc[idx].index)).abs()
    else:
        corr = X.corrwith(pd.Series(y, index=X.index)).abs()
    return corr.sort_values(ascending=False).head(max_features).index.tolist()

def build_prototype_context(
    X_majority, y_majority, X_minority, y_minority, max_context_rows, random_state
):
    n_minority = len(X_minority)
    n_majority_keep = max(max_context_rows - n_minority, max(n_minority, 1))
    rng = np.random.RandomState(random_state)

    n_maj = len(X_majority)
    if n_maj > TABPFN_MAJORITY_POOL:
        pool_idx = rng.choice(n_maj, size=TABPFN_MAJORITY_POOL, replace=False)
        X_pool = X_majority.iloc[pool_idx]
        y_pool = y_majority[pool_idx] if hasattr(y_majority, "__getitem__") else y_majority.iloc[pool_idx]
    else:
        X_pool, y_pool = X_majority, y_majority

    if len(X_pool) > n_majority_keep:

        k = min(n_majority_keep, len(X_pool))
        kmeans = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=1,
            batch_size=2048,
            max_iter=50,
        )
        X_np = X_pool.to_numpy(dtype=np.float32, copy=False)
        kmeans.fit(X_np)

        nearest_idx = kmeans.transform(X_np).argmin(axis=0)
        X_majority_proto = X_pool.iloc[nearest_idx]
        if hasattr(y_pool, "iloc"):
            y_majority_proto = y_pool.iloc[nearest_idx]
        else:
            y_majority_proto = y_pool[nearest_idx]
        del kmeans, X_np
    else:
        X_majority_proto, y_majority_proto = X_pool, y_pool

    X_context = pd.concat([X_majority_proto, X_minority], axis=0)
    if hasattr(y_majority_proto, "values"):
        y_context = np.concatenate(
            [np.asarray(y_majority_proto), np.asarray(y_minority)]
        )
    else:
        y_context = np.concatenate([y_majority_proto, np.asarray(y_minority)])
    free_memory()
    return X_context, y_context

def run_tabpfn_pipeline(
    X_train,
    y_train,
    groups_train,
    X_test,
    max_context_rows=TABPFN_MAX_CONTEXT_ROWS,
    max_features=TABPFN_MAX_FEATURES,
    random_state=RANDOM_STATE,
    years_train=None,
):
    if not _HAS_TABPFN:
        raise ImportError("tabpfn is not installed")

    fit_idx, val_idx = split_indices(
        groups_train,
        years=years_train,
        test_size=VAL_FRACTION_OF_TRAIN,
        random_state=random_state,
    )
    X_fit_raw, X_val_raw = _take(X_train, fit_idx), _take(X_train, val_idx)
    y_fit, y_val = y_train[fit_idx], y_train[val_idx]

    pre = TrainOnlyPreprocessor()
    X_fit_p = pre.fit_transform(X_fit_raw).reset_index(drop=True)
    X_val_p = pre.transform(X_val_raw).reset_index(drop=True)
    X_test_p = pre.transform(X_test)

    feature_subset = select_top_features_by_correlation(X_fit_p, y_fit, max_features)
    X_fit = X_fit_p[feature_subset]
    X_val = X_val_p[feature_subset]
    Xte = X_test_p[feature_subset]

    maj_mask = y_fit == 0
    min_mask = ~maj_mask
    X_context, y_context = build_prototype_context(
        X_fit.iloc[np.flatnonzero(maj_mask)],
        y_fit[maj_mask],
        X_fit.iloc[np.flatnonzero(min_mask)],
        y_fit[min_mask],
        max_context_rows,
        random_state,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = TabPFNClassifier(device=device)
    clf.fit(X_context.to_numpy(dtype=np.float32), np.asarray(y_context))

    val_scores = clf.predict_proba(X_val.to_numpy(dtype=np.float32))[:, 1]
    threshold = find_best_threshold(y_val, val_scores)
    test_scores = clf.predict_proba(Xte.to_numpy(dtype=np.float32))[:, 1]
    y_pred = (test_scores >= threshold).astype(np.int8)

    del clf, X_context, X_fit, X_val, Xte, pre
    free_memory()
    return y_pred, test_scores

def print_confusion_matrix(y_true, y_pred, model_name: str) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"{model_name}: TP={tp} FN={fn} FP={fp} TN={tn}")
    return {"model": model_name, "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)}

def plot_pr_curves(pr_curve_data, plot_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, y_true, y_score in pr_curve_data:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ax.plot(recall, precision, label=model_name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (canonical test split)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pr_curves.png"))
    plt.close(fig)

def plot_feature_importance(model, feature_cols, model_name: str, output_dir: str, plot_dir: str) -> None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return
    imp_series = (
        pd.Series(importances, index=feature_cols)
        .sort_values(ascending=False)
        .head(FEATURE_IMPORTANCE_TOP_N)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    imp_series.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(f"{model_name}: Top {FEATURE_IMPORTANCE_TOP_N} Feature Importances")
    plt.tight_layout()
    fname = f"feature_importance_{model_name.lower().replace(' ', '_')}"
    plt.savefig(os.path.join(plot_dir, f"{fname}.png"))
    plt.close(fig)
    imp_series.to_csv(os.path.join(output_dir, f"{fname}.csv"))

def aggregate_metrics(metrics_list, model_name: str) -> dict:
    frame = pd.DataFrame(metrics_list)
    agg = {"model": model_name}
    metric_cols = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    for k in PRECISION_AT_K:
        metric_cols.append(f"precision_at_{k}")
        metric_cols.append(f"recall_at_{k}")
    for col in metric_cols:
        if col not in frame.columns:
            continue
        agg[f"{col}_mean"] = frame[col].mean()
        agg[f"{col}_std"] = frame[col].std(ddof=0) if len(frame) > 1 else 0.0
    return agg

def evaluate_across_splits(
    run_fn, X, y, groups, model_name: str, n_repeats=N_OUTER_SPLITS, meta=None
) -> dict:
    metrics_list = []
    years = meta[YEAR_COL].to_numpy() if meta is not None and YEAR_COL in meta.columns else None

    if USE_TIME_FORWARD_SPLIT and years is not None:
        folds = time_forward_stability_folds(years, n_folds=n_repeats)
        if not folds:
            folds = [time_forward_holdout_indices(years, test_size=TEST_SIZE)]
    else:
        folds = [
            group_split_indices(groups, random_state=RANDOM_STATE + i)
            for i in range(n_repeats)
        ]

    for i, (train_idx, test_idx) in enumerate(folds):
        X_tr, X_te = _take(X, train_idx), _take(X, test_idx)
        y_tr, y_te = y[train_idx], y[test_idx]
        g_tr = groups[train_idx]
        years_tr = years[train_idx] if years is not None else None
        if meta is not None:
            meta_tr = _take_meta(meta, train_idx)
            meta_te = _take_meta(meta, test_idx)
            X_tr, X_te = apply_split_features(
                X_tr, X_te, meta_tr, meta_te, random_state=RANDOM_STATE + i
            )
        else:
            X_tr, X_te = add_kmeans_distance_features(
                X_tr, X_te, random_state=RANDOM_STATE + i
            )
        y_pred, y_score = run_fn(X_tr, y_tr, g_tr, X_te, years_tr)
        metrics_list.append(evaluate_predictions(y_te, y_pred, y_score, model_name))
        del X_tr, X_te, y_tr, y_te, g_tr, y_pred, y_score
        free_memory()
    return aggregate_metrics(metrics_list, model_name)

def plot_metric_comparison(results_df: pd.DataFrame, plot_dir: str, title_suffix: str = "") -> None:
    metrics = ["f1_mean", "roc_auc_mean", "pr_auc_mean"]
    errors = ["f1_std", "roc_auc_std", "pr_auc_std"]

    if "precision_at_200_mean" in results_df.columns:
        metrics = ["precision_at_200_mean", "pr_auc_mean", "roc_auc_mean"]
        errors = ["precision_at_200_std", "pr_auc_std", "roc_auc_std"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    width = 0.25
    for i, (m, e) in enumerate(zip(metrics, errors)):
        if m not in results_df.columns:
            continue
        ax.bar(
            x + i * width,
            results_df[m],
            width,
            yerr=results_df[e] if e in results_df.columns else None,
            label=m.replace("_mean", ""),
            capsize=3,
        )
    ax.set_xticks(x + width)
    ax.set_xticklabels(results_df["model"], rotation=20)
    ax.set_ylabel("Score")
    split_mode = "time-forward" if USE_TIME_FORWARD_SPLIT else "company-grouped"
    title = f"Model Comparison: mean +/- std across {N_OUTER_SPLITS} {split_mode} splits"
    if title_suffix:
        title = f"{title} ({title_suffix})"
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "model_comparison.png"))
    plt.close(fig)

def _stability_suite(
    X, y, groups, templates: dict, feature_set_tag: str = "full", meta=None
) -> list[dict]:
    results = []

    def collect(name, fn):
        print(f"  Stability [{feature_set_tag}]: {name}")
        row = evaluate_across_splits(fn, X, y, groups, name, meta=meta)
        row["feature_set"] = feature_set_tag
        results.append(row)
        free_memory()

    collect(
        "Altman Z-score",
        lambda Xtr, ytr, gtr, Xte, years_tr=None: run_altman(Xtr, ytr, gtr, Xte),
    )

    if "logreg" in templates:
        collect(
            "Logistic Regression",
            lambda Xtr, ytr, gtr, Xte, years_tr=None: fit_predict_with_threshold(
                clone(templates["logreg"]), Xtr, ytr, gtr, Xte, years_train=years_tr
            ),
        )
    if "rf" in templates:
        collect(
            "Random Forest",
            lambda Xtr, ytr, gtr, Xte, years_tr=None: fit_predict_with_threshold(
                clone(templates["rf"]), Xtr, ytr, gtr, Xte, years_train=years_tr
            ),
        )
    if "xgb" in templates:
        collect(
            "XGBoost",
            lambda Xtr, ytr, gtr, Xte, years_tr=None: fit_predict_with_threshold(
                clone(templates["xgb"]), Xtr, ytr, gtr, Xte, years_train=years_tr
            ),
        )
    if ADD_TREE_ENSEMBLE and "xgb" in templates and "rf" in templates:
        collect(
            "Ensemble (XGB+RF)",
            lambda Xtr, ytr, gtr, Xte, years_tr=None: fit_predict_tree_ensemble(
                templates["xgb"], templates["rf"], Xtr, ytr, gtr, Xte, years_train=years_tr
            ),
        )

    for mode in AE_SCORE_MODES:
        collect(
            f"Autoencoder ({mode})",
            lambda Xtr, ytr, gtr, Xte, years_tr=None, m=mode: run_autoencoder_pipeline(
                Xtr, ytr, gtr, Xte, noise_std=0.0, score_mode=m, years_train=years_tr
            ),
        )
        collect(
            f"Denoising Autoencoder ({mode})",
            lambda Xtr, ytr, gtr, Xte, years_tr=None, m=mode: run_autoencoder_pipeline(
                Xtr, ytr, gtr, Xte, noise_std=DENOISING_NOISE_STD, score_mode=m, years_train=years_tr
            ),
        )
    if _HAS_TABPFN:
        try:
            collect(
                "TabPFN",
                lambda Xtr, ytr, gtr, Xte, years_tr=None: run_tabpfn_pipeline(
                    Xtr, ytr, gtr, Xte, years_train=years_tr
                ),
            )
        except Exception as exc:
            print(f"  TabPFN stability skipped: {exc}")
    return results

def _write_precision_at_k_table(results_df: pd.DataFrame, horizon: str) -> None:

    cols = ["horizon", "horizon_label", "role", "feature_set", "model"]
    for k in PRECISION_AT_K:
        cols.extend([f"precision_at_{k}_mean", f"precision_at_{k}_std", f"recall_at_{k}_mean"])
    cols.extend(["pr_auc_mean", "roc_auc_mean", "f1_mean"])
    cols = [c for c in cols if c in results_df.columns]
    watch = results_df[cols].copy()
    path = precision_at_k_path(horizon)
    watch.to_csv(path, index=False)
    print(f"Watchlist metrics (Precision@K) saved to: {path}")

    if "precision_at_200_mean" in watch.columns:
        print("\n--- Watchlist snapshot (Precision@200 mean) ---")
        show = watch[["model", "feature_set", "precision_at_200_mean", "recall_at_200_mean", "pr_auc_mean"]]
        print(show.round(4).to_string(index=False))

def run_modeling_for_horizon(horizon: str) -> pd.DataFrame:
    label = horizon_label(horizon)
    role = horizon_role(horizon)
    data_path = cleaned_data_path(horizon)
    output_dir = out_dir(horizon)
    plot_dir = model_plot_dir(horizon)

    print("=" * 70)
    print(f"HORIZON: {horizon} ({label})")
    print(f"Role: {role}" + (" — main model" if horizon == PRIMARY_HORIZON else " — secondary model"))
    print(f"N_JOBS={N_JOBS} TREE_N_JOBS={TREE_N_JOBS} TUNE_MAX_ROWS={TUNE_MAX_ROWS}")
    split_mode = "time-forward" if USE_TIME_FORWARD_SPLIT else "company-grouped"
    print(
        f"Train-only impute/winsorize | {split_mode} splits | Precision@K | "
        f"peer_train_only={PEER_STATS_TRAIN_ONLY and ADD_PEER_RELATIVE_FEATURES} "
        f"lag2={ADD_LAG2_FEATURES} kmeans={ADD_KMEANS_FEATURES} ensemble={ADD_TREE_ENSEMBLE}"
    )
    print("=" * 70)

    if not os.path.isfile(data_path):
        raise FileNotFoundError(
            f"Cleaned data not found for '{horizon}': {data_path}\n"
            "Run bankruptcy_eda.py first for this horizon."
        )

    setup_environment(output_dir, plot_dir)

    df = load_cleaned_data(data_path, output_dir=output_dir)
    print(
        f"Loaded cleaned data (after year filter): {df.shape[0]:,} x {df.shape[1]} "
        f"({df.memory_usage(deep=True).sum() / 1e6:.1f} MB)"
    )

    X, y, groups, feature_cols, meta = build_feature_matrix(df, drop_flag_cols=False)
    del df
    free_memory()
    years_all = meta[YEAR_COL].to_numpy() if YEAR_COL in meta.columns else None
    print(
        f"Feature matrix [full]: {X.shape[0]:,} x {X.shape[1]}, "
        f"mem={X.memory_usage(deep=True).sum() / 1e6:.1f} MB"
    )

    train_idx, test_idx = split_indices(groups, years=years_all)
    describe_split(years_all if years_all is not None else np.zeros(len(groups)), train_idx, test_idx, tag="canonical")
    split_note = os.path.join(output_dir, "modeling_split_note.txt")
    with open(split_note, "w", encoding="utf-8") as f:
        f.write(f"USE_TIME_FORWARD_SPLIT={USE_TIME_FORWARD_SPLIT}\n")
        f.write(f"PEER_STATS_TRAIN_ONLY={PEER_STATS_TRAIN_ONLY}\n")
        if years_all is not None:
            f.write(f"train_years={sorted(set(int(x) for x in years_all[train_idx]))}\n")
            f.write(f"test_years={sorted(set(int(x) for x in years_all[test_idx]))}\n")
        f.write(f"n_train={len(train_idx)} n_test={len(test_idx)}\n")
    print(f"  split note: {split_note}")

    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]
    years_train = years_all[train_idx] if years_all is not None else None
    meta_train = _take_meta(meta, train_idx)
    meta_test = _take_meta(meta, test_idx)

    print("Adding train-only peer + K-Means features...")
    X_train, X_test = apply_split_features(
        X_train, X_test, meta_train, meta_test, random_state=RANDOM_STATE
    )
    feature_cols = list(X_train.columns)

    print("Tuning Logistic Regression...")
    logreg_template = tune_logistic_regression(
        X_train, y_train, groups_train, output_dir, years_train=years_train
    )
    print("Tuning Random Forest...")
    rf_template = tune_random_forest(
        X_train, y_train, groups_train, output_dir, years_train=years_train
    )
    print("Tuning XGBoost...")
    xgb_template = tune_xgboost(
        X_train, y_train, groups_train, output_dir, years_train=years_train
    )
    templates = {"logreg": logreg_template, "rf": rf_template, "xgb": xgb_template}

    confusion_rows = []
    pr_curve_data = []
    canonical_metrics = []

    def _eval_one(name, pred_score):
        if pred_score is None:
            return
        y_pred, y_score = pred_score
        confusion_rows.append(print_confusion_matrix(y_test, y_pred, name))
        pr_curve_data.append((name, y_test, y_score))
        m = evaluate_predictions(y_test, y_pred, y_score, name)
        m["feature_set"] = "full"
        canonical_metrics.append(m)

        bits = [f"P@{k}={m[f'precision_at_{k}']:.4f}" for k in PRECISION_AT_K]
        print(f"  {name}: " + " ".join(bits) + f"  PR-AUC={m['pr_auc']:.4f}")

    print("Evaluating Altman Z-score...")
    _eval_one("Altman Z-score", altman_zscore_model(X_test))

    print("Evaluating Logistic Regression...")
    _eval_one(
        "Logistic Regression",
        fit_predict_with_threshold(
            clone(logreg_template), X_train, y_train, groups_train, X_test, years_train=years_train
        ),
    )
    free_memory()

    print("Evaluating Random Forest...")
    model = clone(rf_template)
    y_pred, y_score = fit_predict_with_threshold(
        model, X_train, y_train, groups_train, X_test, years_train=years_train
    )
    _eval_one("Random Forest", (y_pred, y_score))

    plot_feature_importance(model, list(X_train.columns), "Random Forest", output_dir, plot_dir)
    del model, y_pred
    free_memory()

    print("Evaluating XGBoost...")
    model = clone(xgb_template)
    y_pred, y_score = fit_predict_with_threshold(
        model, X_train, y_train, groups_train, X_test, years_train=years_train
    )
    _eval_one("XGBoost", (y_pred, y_score))

    plot_feature_importance(model, list(X_train.columns), "XGBoost", output_dir, plot_dir)
    del model, y_pred
    free_memory()

    if ADD_TREE_ENSEMBLE:
        print("Evaluating Ensemble (XGB+RF)...")
        _eval_one(
            "Ensemble (XGB+RF)",
            fit_predict_tree_ensemble(
                xgb_template, rf_template, X_train, y_train, groups_train, X_test,
                years_train=years_train,
            ),
        )
        free_memory()

    print(f"Evaluating Autoencoder (modes={list(AE_SCORE_MODES)}; train once, score thrice)...")
    ae_by_mode = run_autoencoder_all_score_modes(
        X_train, y_train, groups_train, X_test, noise_std=0.0, modes=AE_SCORE_MODES,
        years_train=years_train,
    )
    for mode, pair in ae_by_mode.items():
        _eval_one(f"Autoencoder ({mode})", pair)
    del ae_by_mode
    free_memory()

    print(f"Evaluating Denoising Autoencoder (modes={list(AE_SCORE_MODES)})...")
    dae_by_mode = run_autoencoder_all_score_modes(
        X_train,
        y_train,
        groups_train,
        X_test,
        noise_std=DENOISING_NOISE_STD,
        modes=AE_SCORE_MODES,
        years_train=years_train,
    )
    for mode, pair in dae_by_mode.items():
        _eval_one(f"Denoising Autoencoder ({mode})", pair)
    del dae_by_mode
    free_memory()

    if _HAS_TABPFN:
        print("Evaluating TabPFN...")
        try:
            _eval_one(
                "TabPFN",
                run_tabpfn_pipeline(
                    X_train, y_train, groups_train, X_test, years_train=years_train
                ),
            )
        except Exception as exc:
            print(f"TabPFN failed for {horizon}: {exc}")
        free_memory()
    else:
        print("TabPFN not installed — skipping.")

    pd.DataFrame(confusion_rows).to_csv(
        os.path.join(output_dir, "confusion_matrices.csv"), index=False
    )
    if canonical_metrics:
        pd.DataFrame(canonical_metrics).to_csv(
            os.path.join(output_dir, "canonical_split_metrics.csv"), index=False
        )
    plot_pr_curves(pr_curve_data, plot_dir)
    del pr_curve_data, confusion_rows, X_train, X_test, y_train, y_test, groups_train
    free_memory()

    print(
        f"\nStability evaluation across {N_OUTER_SPLITS} {split_mode} splits [full features]..."
    )
    stability_results = _stability_suite(
        X, y, groups, templates, feature_set_tag="full", meta=meta
    )
    del templates
    free_memory()

    if RUN_FLAG_ABLATION:
        print("\n" + "-" * 70)
        print("FLAG ABLATION — retrain without Insolvency_flag / Loss_flag / Equity_ratio_classification")
        print("-" * 70)
        df = load_cleaned_data(data_path, output_dir=None)
        X_ab, y_ab, g_ab, _, meta_ab = build_feature_matrix(df, drop_flag_cols=True)
        del df
        free_memory()
        years_ab = meta_ab[YEAR_COL].to_numpy() if YEAR_COL in meta_ab.columns else None
        tr_idx, te_idx = split_indices(g_ab, years=years_ab)
        describe_split(years_ab if years_ab is not None else np.zeros(len(g_ab)), tr_idx, te_idx, tag="ablation")
        Xtr, Xte = X_ab.iloc[tr_idx].reset_index(drop=True), X_ab.iloc[te_idx].reset_index(drop=True)
        ytr, gtr = y_ab[tr_idx], g_ab[tr_idx]
        years_tr = years_ab[tr_idx] if years_ab is not None else None
        meta_tr = _take_meta(meta_ab, tr_idx)
        meta_te = _take_meta(meta_ab, te_idx)
        Xtr, _ = apply_split_features(Xtr, Xte, meta_tr, meta_te, random_state=RANDOM_STATE)
        del Xte
        print("Tuning ablation models (XGB + LR only for speed)...")
        logreg_ab = tune_logistic_regression(Xtr, ytr, gtr, output_dir, years_train=years_tr)
        xgb_ab = tune_xgboost(Xtr, ytr, gtr, output_dir, years_train=years_tr)
        del Xtr, ytr, gtr
        free_memory()
        ab_templates = {"logreg": logreg_ab, "xgb": xgb_ab}
        stability_results.extend(
            _stability_suite(
                X_ab, y_ab, g_ab, ab_templates, feature_set_tag="no_flags", meta=meta_ab
            )
        )
        del X_ab, y_ab, g_ab, meta_ab, ab_templates, logreg_ab, xgb_ab
        free_memory()

        ab_df = pd.DataFrame(stability_results)
        ab_focus = ab_df[ab_df["model"].isin(["XGBoost", "Logistic Regression"])].copy()
        if len(ab_focus):
            ab_focus.to_csv(ablation_comparison_path(horizon), index=False)
            print(f"Flag ablation table saved to: {ablation_comparison_path(horizon)}")
            if "precision_at_200_mean" in ab_focus.columns:
                print(ab_focus[
                    ["model", "feature_set", "precision_at_200_mean", "pr_auc_mean", "f1_mean"]
                ].round(4).to_string(index=False))

    results_df = pd.DataFrame(stability_results).round(4)
    results_df.insert(0, "horizon", horizon)
    results_df.insert(1, "horizon_label", label)
    results_df.insert(2, "role", role)
    if "feature_set" not in results_df.columns:
        results_df.insert(3, "feature_set", "full")

    print("\n" + "=" * 70)
    print(f"RESULTS {horizon} ({label})")
    print("=" * 70)
    print(results_df.to_string(index=False))
    results_df.to_csv(model_comparison_path(horizon), index=False)
    _write_precision_at_k_table(results_df, horizon)

    ae_mask = results_df["model"].astype(str).str.startswith("Autoencoder") | results_df[
        "model"
    ].astype(str).str.startswith("Denoising Autoencoder")
    if "feature_set" in results_df.columns:
        ae_tbl = results_df[ae_mask & (results_df["feature_set"] == "full")].copy()
    else:
        ae_tbl = results_df[ae_mask].copy()
    if len(ae_tbl):
        ae_path = ae_score_comparison_path(horizon)
        prefer = [
            c
            for c in [
                "horizon",
                "model",
                "precision_at_100_mean",
                "precision_at_200_mean",
                "precision_at_500_mean",
                "pr_auc_mean",
                "roc_auc_mean",
                "f1_mean",
            ]
            if c in ae_tbl.columns
        ]
        ae_tbl[prefer].to_csv(ae_path, index=False)
        print(f"AE score-mode comparison saved to: {ae_path}")
        print(ae_tbl[prefer].round(4).to_string(index=False))

    plot_df = results_df[results_df.get("feature_set", "full") == "full"] if "feature_set" in results_df.columns else results_df
    if len(plot_df):
        plot_metric_comparison(plot_df, plot_dir, title_suffix=f"{horizon} · {label}")
    plt.close("all")
    free_memory()
    return results_df

def write_combined_comparison(horizon_tables: list[pd.DataFrame]) -> pd.DataFrame:
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    combined = pd.concat(horizon_tables, ignore_index=True)
    role_order = {"PRIMARY": 0, "SECONDARY": 1, "OTHER": 2}
    combined["_role_ord"] = combined["role"].map(role_order).fillna(9)
    sort_cols = ["_role_ord", "horizon"]
    if "feature_set" in combined.columns:
        sort_cols.append("feature_set")
    sort_cols.append("model")
    combined = combined.sort_values(sort_cols).drop(columns="_role_ord")

    out_path = combined_model_comparison_path()
    combined.to_csv(out_path, index=False)

    main = combined
    if "feature_set" in combined.columns:
        main = combined[combined["feature_set"] == "full"].copy()
        if main.empty:
            main = combined

    print("\n" + "=" * 70)
    print("COMBINED MODEL COMPARISON — h2 (PRIMARY) vs h3 (SECONDARY)")
    print("Metrics: mean ± std | company-grouped splits | train-only preprocess")
    print("=" * 70)
    prefer_cols = [
        "horizon", "horizon_label", "role", "model",
        "precision_at_100_mean", "precision_at_200_mean", "precision_at_500_mean",
        "pr_auc_mean", "roc_auc_mean", "f1_mean",
    ]
    prefer_cols = [c for c in prefer_cols if c in main.columns]
    print(main[prefer_cols].round(4).to_string(index=False))
    print(f"\nFull combined table saved to: {out_path}")

    summary_md = os.path.join(SUMMARY_DIR, "model_comparison_h2_h3.md")
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Model comparison: h2 (primary) vs h3 (secondary)\n\n")
        f.write(
            "V4FinBench **financial-distress** early warning "
            f"(h2 = {horizon_label(PRIMARY_HORIZON)} main, "
            f"h3 = {horizon_label('h3')} secondary).\n\n"
            f"- {'Time-forward' if USE_TIME_FORWARD_SPLIT else 'Company-grouped'} splits "
            f"(n={N_OUTER_SPLITS}), train-only impute/winsorize\n"
            f"- {'Train-only sector-year peer stats' if PEER_STATS_TRAIN_ONLY else 'Full-sample peer stats'}\n"
            "- Thresholds calibrated on time-forward (or grouped) validation\n"
            "- Features: panel lag1/lag2/YoY, peer residuals, missing indicators, "
            "Altman Z, train-only K-Means distances\n"
            "- XGBoost: AUCPR + early stopping; soft-vote Ensemble (XGB+RF)\n"
            "- **Precision@K** = of the K highest-risk firms, how many truly distress "
            "(fund/auditor watchlist metric)\n\n"
        )
        f.write("## Full feature set\n\n")
        f.write("| horizon | role | model | P@100 | P@200 | P@500 | PR-AUC | ROC-AUC | F1 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for _, row in main.iterrows():
            def g(col, default=float("nan")):
                return row[col] if col in row.index else default

            f.write(
                f"| {row['horizon']} ({row['horizon_label']}) | {row['role']} | {row['model']} | "
                f"{g('precision_at_100_mean'):.4f} | "
                f"{g('precision_at_200_mean'):.4f} | "
                f"{g('precision_at_500_mean'):.4f} | "
                f"{g('pr_auc_mean'):.4f} | "
                f"{g('roc_auc_mean'):.4f} | "
                f"{g('f1_mean'):.4f} |\n"
            )
        if "feature_set" in combined.columns and (combined["feature_set"] == "no_flags").any():
            f.write("\n## Flag ablation (no Insolvency_flag / Loss_flag / Equity_ratio_classification)\n\n")
            ab = combined[combined["feature_set"] == "no_flags"]
            f.write("| horizon | model | P@200 | PR-AUC | F1 |\n")
            f.write("|---|---|---|---|---|\n")
            for _, row in ab.iterrows():
                f.write(
                    f"| {row['horizon']} | {row['model']} | "
                    f"{row.get('precision_at_200_mean', float('nan')):.4f} | "
                    f"{row.get('pr_auc_mean', float('nan')):.4f} | "
                    f"{row.get('f1_mean', float('nan')):.4f} |\n"
                )
        f.write(f"\nSource CSV: `{out_path}`\n")
    print(f"Markdown summary saved to: {summary_md}")
    return combined

def main(horizons=None) -> None:
    if horizons is None:
        horizons = list(HORIZONS)

    print(f"Modeling pipeline — horizons in order: {horizons}")
    print(f"N_JOBS={N_JOBS} TREE_N_JOBS={TREE_N_JOBS} TUNE_MAX_ROWS={TUNE_MAX_ROWS}")
    print(f"Project root: {PROJECT_ROOT}")

    horizon_tables: list[pd.DataFrame] = []
    for i, horizon in enumerate(horizons, start=1):
        print("\n" + "#" * 70)
        print(f"# [{i}/{len(horizons)}] Modeling for {horizon} ({horizon_label(horizon)})")
        print("#" * 70 + "\n")
        results_df = run_modeling_for_horizon(horizon)
        horizon_tables.append(results_df)
        print(f"\nFinished modeling for {horizon}. Memory released before next horizon.")
        free_memory()

    if horizon_tables:
        write_combined_comparison(horizon_tables)

    print("\n" + "#" * 70)
    print("All horizons complete for modeling.")
    print(f"Primary (h2) table:   {model_comparison_path(PRIMARY_HORIZON)}")
    if len(horizons) > 1:
        print(f"Secondary (h3) table: {model_comparison_path(horizons[1])}")
    print(f"Combined h2+h3 table: {combined_model_comparison_path()}")
    print("#" * 70)

if __name__ == "__main__":
    cli_horizons = sys.argv[1:] if len(sys.argv) > 1 else None
    main(cli_horizons)
