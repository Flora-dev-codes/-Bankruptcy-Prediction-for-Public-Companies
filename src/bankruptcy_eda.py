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
import seaborn as sns
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from constants import (
    EDA_KMEANS_CLUSTERS,
    EDA_PLOT_SAMPLE_N,
    EDA_UNSUPERVISED_SAMPLE_N,
    FEATURE_DTYPE,
    FINANCIAL_NAICS,
    FLAG_COLS,
    FULLY_EMPTY_COLS,
    HORIZONS,
    ID_COLS,
    MISSING_COL_DROP_THRESHOLD,
    PANEL_KEY_RATIO,
    PLOT_DPI,
    PRIMARY_HORIZON,
    RANDOM_STATE,
    SECONDARY_HORIZON,
    SECTOR_COL,
    STORY_RATIO_COLS,
    TARGET_COL,
    YEAR_COL,
    cleaned_data_path,
    eda_plot_dir,
    free_memory,
    horizon_label,
    horizon_role,
    out_dir,
    raw_data_path,
)

_log_lines: list[str] = []

def log(msg: str = "") -> None:
    print(msg)
    _log_lines.append(str(msg))

def setup_environment(plot_dir: str) -> None:
    sns.set_style("whitegrid")
    plt.rcParams["figure.dpi"] = PLOT_DPI
    os.makedirs(plot_dir, exist_ok=True)

def _downcast_frame(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:

    for c in numeric_cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="float").astype(FEATURE_DTYPE, copy=False)
    for c in df.columns:
        if c in numeric_cols or c == TARGET_COL:
            continue
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(FEATURE_DTYPE, copy=False)
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype(np.int8, copy=False)
    return df

def _plot_sample(df: pd.DataFrame, n: int = EDA_PLOT_SAMPLE_N) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.sample(n, random_state=RANDOM_STATE)

def load_data(path: str):
    log("=" * 70)
    log("PART A - DESCRIPTIVE ANALYSIS")
    log("=" * 70)

    df = pd.read_parquet(path, engine="pyarrow")
    log(f"\nRaw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    log(f"Raw memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    if TARGET_COL not in df.columns:
        candidates = [
            c
            for c in df.columns
            if any(k in c.lower() for k in ["label", "target", "distress", "bankrupt", "default"])
        ]
        raise ValueError(
            f"TARGET_COL='{TARGET_COL}' not found. Candidates in this file: {candidates}. "
            "Update TARGET_COL in constants.py and re-run."
        )

    drop_empty = [c for c in FULLY_EMPTY_COLS if c in df.columns]
    if drop_empty:
        df.drop(columns=drop_empty, inplace=True)

    target_snapshot = df[TARGET_COL].astype(np.int8).copy()
    missing_rates = df.isna().mean()

    numeric_cols = [
        c
        for c in df.select_dtypes(include="number").columns
        if c != TARGET_COL and c not in ID_COLS and c not in FLAG_COLS
    ]

    log(f"Target column: {TARGET_COL}")
    log(f"Identifier/metadata columns (excluded from ratio cleaning): {list(ID_COLS)}")
    log(f"Flag/categorical columns (excluded from winsorization): {list(FLAG_COLS)}")
    log(f"Numeric ratio feature columns: {len(numeric_cols)}")

    return df, numeric_cols, missing_rates, target_snapshot

def check_missingness_bias(
    missing_rates: pd.Series,
    target_snapshot: pd.Series,
    high_missing_cols: list[str],
    output_dir: str,
    df: pd.DataFrame,
) -> None:

    log("\n" + "-" * 70)
    log("MISSINGNESS BIAS CHECK - dropped / mostly-empty columns vs target")
    log("-" * 70)

    cols_to_check = list(
        dict.fromkeys(list(FULLY_EMPTY_COLS) + high_missing_cols + ["sector_2", "sector_3", "sector_4"])
    )
    cols_to_check = [c for c in cols_to_check if c in df.columns or c in missing_rates.index]

    healthy_mask = target_snapshot.to_numpy() == 0
    atrisk_mask = ~healthy_mask
    healthy_total = int(healthy_mask.sum())
    atrisk_total = int(atrisk_mask.sum())

    bias_rows = []
    for c in cols_to_check:
        if c not in df.columns:

            bias_rows.append(
                {
                    "column": c,
                    "healthy_missing_n": healthy_total,
                    "healthy_missing_%": 100.0,
                    "atrisk_missing_n": atrisk_total,
                    "atrisk_missing_%": 100.0,
                    "gap_pp": 0.0,
                }
            )
            continue
        col_na = df[c].isna().to_numpy()
        healthy_missing = int(col_na[healthy_mask].sum())
        atrisk_missing = int(col_na[atrisk_mask].sum())
        healthy_pct = healthy_missing / max(healthy_total, 1) * 100
        atrisk_pct = atrisk_missing / max(atrisk_total, 1) * 100
        bias_rows.append(
            {
                "column": c,
                "healthy_missing_n": healthy_missing,
                "healthy_missing_%": round(healthy_pct, 2),
                "atrisk_missing_n": atrisk_missing,
                "atrisk_missing_%": round(atrisk_pct, 2),
                "gap_pp": round(atrisk_pct - healthy_pct, 2),
            }
        )

    bias_df = pd.DataFrame(bias_rows).sort_values("gap_pp", key=abs, ascending=False)
    log(bias_df.to_string(index=False))
    bias_df.to_csv(os.path.join(output_dir, "missingness_bias_check.csv"), index=False)

def clean_data(df, numeric_cols, missing_rates, target_snapshot, output_dir: str):

    log("\n" + "=" * 70)
    log("CLEANING (leakage-safe: no global impute / winsorize)")
    log("=" * 70)

    n_before = len(df)
    df.drop_duplicates(inplace=True)
    log(f"Duplicates removed: {n_before - len(df):,}")
    if len(target_snapshot) != len(df):
        target_snapshot = df[TARGET_COL].astype(np.int8)

    num_block = df[numeric_cols]
    inf_count = int(np.isinf(num_block.to_numpy(dtype=np.float64, copy=False)).sum())
    df[numeric_cols] = num_block.replace([np.inf, -np.inf], np.nan)
    del num_block
    log(f"Infinite values replaced with NaN: {inf_count:,}")

    missing_pct = df[numeric_cols].isna().mean().sort_values(ascending=False)
    high_missing_cols = missing_pct[missing_pct > MISSING_COL_DROP_THRESHOLD].index.tolist()
    if high_missing_cols:
        df.drop(columns=high_missing_cols, inplace=True)
        numeric_cols = [c for c in numeric_cols if c not in high_missing_cols]
    log(
        f"Columns dropped for >{MISSING_COL_DROP_THRESHOLD:.0%} missing values: "
        f"{len(high_missing_cols)}"
    )
    remaining = missing_pct[missing_pct <= MISSING_COL_DROP_THRESHOLD]
    if len(remaining):
        log(f"Remaining missingness (median across numeric cols): {remaining.median() * 100:.2f}%")
        log(
            "NaNs are KEPT in cleaned_data.parquet — bankruptcy_model.py imputes "
            "with train-fold medians only (no test leakage)."
        )

    check_missingness_bias(missing_rates, target_snapshot, high_missing_cols, output_dir, df)
    del missing_rates
    free_memory()

    for c in FLAG_COLS:
        if c in df.columns and df[c].isna().any():
            mode_val = df[c].mode(dropna=True)
            if len(mode_val):
                df[c] = df[c].fillna(mode_val.iloc[0])
    log("Missing flag columns filled with mode (if any).")

    df = _downcast_frame(df, numeric_cols)
    log(f"\nCleaned shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    log(f"Cleaned memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    free_memory()
    return df, numeric_cols

def analyze_class_balance(df, plot_dir: str, label: str) -> None:
    log("\n" + "=" * 70)
    log("TARGET / CLASS BALANCE")
    log("=" * 70)

    vc = df[TARGET_COL].value_counts()
    vc_pct = df[TARGET_COL].value_counts(normalize=True) * 100
    log(vc.to_string())
    log(vc_pct.round(3).to_string())

    fig, ax = plt.subplots(figsize=(5, 4))
    vc.plot(kind="bar", ax=ax, color=["#2c7fb8", "#d95f0e"])
    ax.set_title(f"Class Balance: At-Risk ({label}) vs Healthy")
    ax.set_xlabel("Class (0 = Healthy, 1 = At Risk)")
    ax.set_ylabel("Number of Company-Years")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "01_class_balance.png"))
    plt.close(fig)

def descriptive_statistics(df, numeric_cols, output_dir: str) -> None:
    log("\n" + "=" * 70)
    log("DESCRIPTIVE STATISTICS (numeric features)")
    log("=" * 70)

    desc = df[numeric_cols].describe().T
    log(desc.round(2).to_string())
    desc.to_csv(os.path.join(output_dir, "descriptive_stats.csv"))
    del desc
    free_memory()

def compare_groups(df, numeric_cols, output_dir: str, plot_dir: str) -> None:
    log("\n" + "=" * 70)
    log("MEAN FEATURE VALUES: AT-RISK vs HEALTHY COMPANIES")
    log("=" * 70)

    group_means = df.groupby(TARGET_COL, sort=True)[numeric_cols].mean().T
    if 0 in group_means.columns and 1 in group_means.columns:
        group_means.columns = ["Healthy_mean", "AtRisk_mean"]
    group_means["abs_diff"] = (group_means.iloc[:, 0] - group_means.iloc[:, 1]).abs()
    top_diff = group_means.sort_values("abs_diff", ascending=False).head(15)
    log(top_diff.round(3).to_string())
    group_means.to_csv(os.path.join(output_dir, "group_means_comparison.csv"))

    top8 = top_diff.head(8).index.tolist()

    plot_df = _plot_sample(df[[TARGET_COL] + top8])
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.flatten(), top8):
        sns.boxplot(
            data=plot_df,
            x=TARGET_COL,
            y=col,
            ax=ax,
            showfliers=False,
            palette=["#2c7fb8", "#d95f0e"],
        )
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    plt.suptitle("Top 8 Most Differentiating Financial Ratios: Healthy vs At-Risk", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "02_top_features_boxplots.png"), bbox_inches="tight")
    plt.close(fig)
    del plot_df, group_means, top_diff
    free_memory()

def correlation_analysis(df, numeric_cols, plot_dir: str) -> None:
    log("\n" + "=" * 70)
    log("CORRELATION ANALYSIS")
    log("=" * 70)

    y = df[TARGET_COL]
    full_target_corr = df[numeric_cols].corrwith(y)
    top_corr_cols = full_target_corr.abs().sort_values(ascending=False).head(20).index.tolist()

    heat_cols = top_corr_cols + [TARGET_COL]
    heat_df = _plot_sample(df[heat_cols])
    corr = heat_df.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation Heatmap: Top 20 Features MOST Correlated with Target")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "03_correlation_heatmap.png"))
    plt.close(fig)

    target_corr_sorted = full_target_corr.sort_values(ascending=False)
    log("Top 10 POSITIVE correlations with target (higher value -> higher distress risk):")
    log(target_corr_sorted.head(10).round(4).to_string())
    log("\nTop 10 NEGATIVE correlations with target (higher value -> lower distress risk):")
    log(target_corr_sorted.tail(10).sort_values().round(4).to_string())
    log(f"\nMax absolute correlation with target: {full_target_corr.abs().max():.3f}")
    del heat_df, corr, full_target_corr
    free_memory()

def trend_over_time(df, plot_dir: str, label: str, output_dir: str) -> None:
    if YEAR_COL not in df.columns:
        return

    log("\n" + "=" * 70)
    log(f"TREND OVER TIME (using column '{YEAR_COL}')")
    log("=" * 70)

    trend = df.groupby(YEAR_COL, sort=True)[TARGET_COL].mean() * 100
    counts = df.groupby(YEAR_COL, sort=True)[TARGET_COL].agg(["sum", "size"])
    counts.columns = ["n_distressed", "n_rows"]
    year_tbl = pd.DataFrame({"distress_rate_%": trend.round(3)}).join(counts)
    log(year_tbl.to_string())
    year_tbl.to_csv(os.path.join(output_dir, "distress_rate_by_year.csv"))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    trend.plot(marker="o", ax=ax, color="#d95f0e")
    ax.set_title(f"Distress Rate ({label}) Over Time")
    ax.set_ylabel("% of companies flagged at risk")
    ax.set_xlabel(YEAR_COL)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "04_trend_over_time.png"))
    plt.close(fig)

def country_breakdown(df, plot_dir: str, output_dir: str, label: str) -> None:

    if "country" not in df.columns:
        return

    log("\n" + "=" * 70)
    log("DISTRESS RATE BY COUNTRY (full data)")
    log("=" * 70)

    country_names = {0: "CZ", 1: "HU", 2: "PL", 3: "SK"}
    g = df.groupby("country", sort=True)[TARGET_COL]
    tbl = pd.DataFrame(
        {
            "distress_rate_%": (g.mean() * 100).round(4),
            "n_distressed": g.sum().astype(int),
            "n_rows": g.size().astype(int),
        }
    )
    tbl["country_name"] = tbl.index.map(lambda x: country_names.get(int(x), str(x)))
    log(tbl.to_string())
    tbl.to_csv(os.path.join(output_dir, "distress_rate_by_country.csv"))

    fig, ax = plt.subplots(figsize=(7, 4))
    plot_s = tbl.set_index("country_name")["distress_rate_%"]
    plot_s.plot(kind="bar", ax=ax, color="#2c7fb8")
    ax.set_ylabel("Distress rate %")
    ax.set_title(f"Distress Rate by Country ({label})")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "06_country_risk.png"))
    plt.close(fig)

def country_year_heatmap(df, plot_dir: str, output_dir: str, label: str) -> None:

    if "country" not in df.columns or YEAR_COL not in df.columns:
        return

    log("\n" + "=" * 70)
    log("DISTRESS RATE BY COUNTRY × YEAR")
    log("=" * 70)

    country_names = {0: "CZ", 1: "HU", 2: "PL", 3: "SK"}
    pivot = (
        df.pivot_table(
            values=TARGET_COL,
            index="country",
            columns=YEAR_COL,
            aggfunc="mean",
        )
        * 100
    )
    pivot.index = pivot.index.map(lambda x: country_names.get(int(x), str(x)))
    log(pivot.round(3).to_string())
    pivot.to_csv(os.path.join(output_dir, "distress_rate_country_year.csv"))

    fig, ax = plt.subplots(figsize=(14, 3.5))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, cbar_kws={"label": "distress %"})
    ax.set_title(f"Distress Rate % by Country × Year ({label})")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "07_country_year_heatmap.png"))
    plt.close(fig)
    free_memory()

def story_ratio_comparison(df, output_dir: str, plot_dir: str, label: str) -> None:

    cols = [c for c in STORY_RATIO_COLS if c in df.columns]
    if not cols:
        return

    log("\n" + "=" * 70)
    log("STORY RATIOS — healthy vs at-risk (full-data medians)")
    log("=" * 70)

    rows = []
    for c in cols:
        med = df.groupby(TARGET_COL)[c].median()
        rows.append(
            {
                "ratio": c,
                "healthy_median": float(med.get(0, np.nan)),
                "atrisk_median": float(med.get(1, np.nan)),
                "gap": float(med.get(1, np.nan) - med.get(0, np.nan))
                if 0 in med.index and 1 in med.index
                else np.nan,
            }
        )
    story = pd.DataFrame(rows)
    log(story.round(4).to_string(index=False))
    story.to_csv(os.path.join(output_dir, "story_ratio_medians.csv"), index=False)

    plot_cols = [TARGET_COL] + cols[:4]
    plot_df = _plot_sample(df[plot_cols].dropna(how="any"))
    n = min(4, len(cols))
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, c in zip(axes, cols[:n]):
        sns.boxplot(
            data=plot_df,
            x=TARGET_COL,
            y=c,
            ax=ax,
            showfliers=False,
            palette=["#2c7fb8", "#d95f0e"],
        )
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("0=healthy 1=at-risk")
    plt.suptitle(f"Key financial ratios ({label})", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "09_story_ratios.png"), bbox_inches="tight")
    plt.close(fig)
    del plot_df
    free_memory()

def sector_breakdown(df, plot_dir: str):
    if SECTOR_COL not in df.columns:
        return df

    log("\n" + "=" * 70)
    log(f"DISTRESS RATE BY SECTOR (using column '{SECTOR_COL}')")
    log("=" * 70)

    sector_rate = (
        df.groupby(SECTOR_COL, sort=False)[TARGET_COL].mean() * 100
    ).sort_values(ascending=False).head(15)
    log(sector_rate.round(3).to_string())

    fig, ax = plt.subplots(figsize=(9, 6))
    sector_rate.plot(kind="barh", ax=ax, color="#2c7fb8")
    ax.set_xlabel("% flagged at risk")
    ax.set_title("Top 15 Highest-Risk Sectors")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "05_sector_risk.png"))
    plt.close(fig)

    df["is_financial_sector"] = df[SECTOR_COL].isin(FINANCIAL_NAICS)
    n_financial = int(df["is_financial_sector"].sum())
    log(
        f"\nCompanies flagged as financial-sector (NAICS {list(FINANCIAL_NAICS)}): "
        f"{n_financial:,} company-years ({n_financial / len(df) * 100:.3f}% of data)"
    )

    if n_financial > 0:
        fin_compare = df.groupby("is_financial_sector")[TARGET_COL].agg(["mean", "size"])
        fin_compare["mean"] = (fin_compare["mean"] * 100).round(3)
        fin_compare.columns = ["distress_rate_%", "n_company_years"]
        fin_compare.index = ["Non-financial", "Financial"]
        log("\nDistress rate: financial vs non-financial companies:")
        log(fin_compare.to_string())

    return df

def qualitative_features_analysis(df):
    log("\n" + "=" * 70)
    log("NON-RATIO / QUALITATIVE FEATURES vs DISTRESS")
    log("=" * 70)

    for col in ["country", "legal_form", "number_of_employees"]:
        if col in df.columns:
            rate = (df.groupby(col, sort=False)[TARGET_COL].mean() * 100).sort_values(ascending=False)
            n = df.groupby(col, sort=False)[TARGET_COL].size()
            summary = pd.DataFrame({"distress_rate_%": rate.round(3), "n_company_years": n})
            log(f"\nDistress rate by '{col}':")
            log(summary.to_string())

    if "incorporation_date_1" in df.columns and YEAR_COL in df.columns:
        inc = df["incorporation_date_1"]
        sample_ok = inc.dropna()
        if len(sample_ok) and sample_ok.between(1850, 2025).mean() > 0.9:
            df["company_age"] = (df[YEAR_COL] - inc).clip(lower=0).astype(FEATURE_DTYPE)
            age_bins = pd.cut(
                df["company_age"],
                bins=[-1, 2, 5, 10, 20, 200],
                labels=["0-2y", "3-5y", "6-10y", "11-20y", "20y+"],
            )
            age_rate = df.groupby(age_bins, observed=True)[TARGET_COL].mean() * 100
            log("\nDistress rate by company age bucket:")
            log(age_rate.round(3).to_string())

    return df

def panel_structure_analysis(df):
    log("\n" + "=" * 70)
    log("PANEL DATA STRUCTURE")
    log("=" * 70)

    if "company" in df.columns:
        years_per_company = df.groupby("company", sort=False)[TARGET_COL].size()
        log(f"Unique companies: {df['company'].nunique():,}")
        log(f"Total company-year rows: {len(df):,}")
        log(f"Average years of history per company: {years_per_company.mean():.2f}")
        log(
            f"Companies with only 1 year of data: {(years_per_company == 1).sum():,} "
            f"({(years_per_company == 1).mean() * 100:.1f}%)"
        )
        del years_per_company

        if YEAR_COL in df.columns:
            df.sort_values(["company", YEAR_COL], inplace=True)

            core_preview = [
                PANEL_KEY_RATIO,
                "Equity/total_assets",
                "Current_assets/short_term_liabilities",
                "EBIT/total_assets",
            ]
            g = df.groupby("company", sort=False)
            n_added = 0
            for key_ratio in core_preview:
                if key_ratio not in df.columns:
                    continue
                yoy = g[key_ratio].diff()
                df[f"{key_ratio}__yoy"] = yoy.astype(FEATURE_DTYPE, errors="ignore")
                n_valid = int(yoy.notna().sum())
                n_added += 1
                log(
                    f"Panel YoY feature '{key_ratio}__yoy': non-missing for {n_valid:,} rows "
                    f"(first year per firm left as NaN; model imputes train-only)."
                )
            if n_added:
                log(f"Added {n_added} panel YoY features for EDA inspection.")

    return df

def unsupervised_exploration(df, numeric_cols, plot_dir: str) -> None:
    log("\n" + "=" * 70)
    log("UNSUPERVISED EXPLORATION: PCA & MINI-BATCH K-MEANS")
    log("=" * 70)

    sample_n = min(EDA_UNSUPERVISED_SAMPLE_N, len(df))
    sample_df = df.sample(sample_n, random_state=RANDOM_STATE)

    X = sample_df[numeric_cols].to_numpy(dtype=np.float64, copy=True)
    col_med = np.nanmedian(X, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    nan_rows, nan_cols = np.where(~np.isfinite(X))
    X[nan_rows, nan_cols] = col_med[nan_cols]
    X = X.astype(np.float32, copy=False)
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    log(
        f"PCA: first 2 components explain {pca.explained_variance_ratio_.sum() * 100:.1f}% "
        f"of total variance across the {len(numeric_cols)} ratio features "
        f"(n={sample_n:,})."
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = np.where(sample_df[TARGET_COL].to_numpy() == 1, "#d95f0e", "#2c7fb8")
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=5, alpha=0.4)
    ax.set_title("PCA (2 components), colored by actual label (orange = at-risk)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "08_pca_scatter.png"))
    plt.close(fig)

    kmeans = MiniBatchKMeans(
        n_clusters=EDA_KMEANS_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=3,
        batch_size=2048,
    )
    clusters = kmeans.fit_predict(X_scaled)
    sample_df = sample_df[[TARGET_COL]].copy()
    sample_df["cluster"] = clusters
    cluster_rate = (sample_df.groupby("cluster")[TARGET_COL].mean() * 100).round(3)
    cluster_size = sample_df.groupby("cluster")[TARGET_COL].size()
    log(f"\nMiniBatchKMeans (k={EDA_KMEANS_CLUSTERS}) cluster sizes and distress rate:")
    log(pd.DataFrame({"n_company_years": cluster_size, "distress_rate_%": cluster_rate}).to_string())

    del sample_df, X, X_scaled, X_pca, clusters
    free_memory()

def save_outputs(df, output_dir: str, plot_dir: str) -> None:
    cleaned_path = os.path.join(output_dir, "cleaned_data.parquet")

    df.to_parquet(cleaned_path, index=False, compression="snappy")
    log("\n" + "=" * 70)
    log(f"Cleaned dataset saved to: {cleaned_path}")
    log(f"Plots saved to: {plot_dir}/")
    log("=" * 70)

    summary_path = os.path.join(output_dir, "eda_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(_log_lines))
    print(f"\nAll done — summary: {summary_path}")

def run_eda_for_horizon(horizon: str) -> None:

    global _log_lines
    _log_lines = []

    data_path = raw_data_path(horizon)
    output_dir = out_dir(horizon)
    plot_dir = eda_plot_dir(horizon)
    label = horizon_label(horizon)
    role = horizon_role(horizon)

    if not os.path.isfile(data_path):
        raise FileNotFoundError(
            f"Raw data not found for horizon '{horizon}': {data_path}\n"
            "Download V4FinBench parquet files into data/raw/."
        )

    os.makedirs(output_dir, exist_ok=True)
    setup_environment(plot_dir)

    log("=" * 70)
    log(f"HORIZON: {horizon} ({label})")
    log(f"Role: {role}" + (" — main model" if horizon == PRIMARY_HORIZON else " — secondary model"))
    log(f"Input: {data_path}")
    log(f"Output: {output_dir}")
    log("=" * 70)

    df, numeric_cols, missing_rates, target_snapshot = load_data(data_path)
    df, numeric_cols = clean_data(df, numeric_cols, missing_rates, target_snapshot, output_dir)
    del target_snapshot
    free_memory()

    analyze_class_balance(df, plot_dir, label)
    descriptive_statistics(df, numeric_cols, output_dir)
    compare_groups(df, numeric_cols, output_dir, plot_dir)
    correlation_analysis(df, numeric_cols, plot_dir)
    trend_over_time(df, plot_dir, label, output_dir)
    country_breakdown(df, plot_dir, output_dir, label)
    country_year_heatmap(df, plot_dir, output_dir, label)
    story_ratio_comparison(df, output_dir, plot_dir, label)

    df = sector_breakdown(df, plot_dir)
    df = qualitative_features_analysis(df)
    df = panel_structure_analysis(df)

    unsupervised_exploration(df, numeric_cols, plot_dir)
    save_outputs(df, output_dir, plot_dir)

    plt.close("all")
    del df, numeric_cols
    free_memory()

def main(horizons=None) -> None:
    if horizons is None:
        horizons = list(HORIZONS)

    print(f"EDA pipeline — horizons in order: {horizons}")
    for i, horizon in enumerate(horizons, start=1):
        print("\n" + "#" * 70)
        print(f"# [{i}/{len(horizons)}] Starting EDA for {horizon} ({horizon_label(horizon)})")
        print("#" * 70 + "\n")
        run_eda_for_horizon(horizon)
        print(f"\nFinished EDA for {horizon}. Memory released before next horizon.")
        free_memory()

    print("\n" + "#" * 70)
    print("All horizons complete for EDA.")
    print(f"Primary cleaned data:   {cleaned_data_path(PRIMARY_HORIZON)}")
    print(f"Secondary cleaned data: {cleaned_data_path(SECONDARY_HORIZON)}")
    print("#" * 70)

if __name__ == "__main__":
    cli_horizons = sys.argv[1:] if len(sys.argv) > 1 else None
    main(cli_horizons)
