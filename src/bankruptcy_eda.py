import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# File paths and output locations
HORIZON = "h2"  # "h2" = 1-year-ahead, "h3" = 2-year-ahead
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw", f"company_years_{HORIZON}.parquet")
# DATA_PATH = f"company_years_{HORIZON}.parquet"
OUT_DIR = f"output_{HORIZON}"
PLOT_DIR = os.path.join(OUT_DIR, "eda_plots")

# Target label to predict
TARGET_COL = "main_label"

# Identifier / metadata columns, excluded from ratio cleaning and modeling
ID_COLS = [
    "num", "emis_id", "company", "industry", "link", "country", "year",
    "state", "legal_form", "operational_status",
    "incorporation_date_1", "incorporation_date_2",
    "sector_1", "sector_2", "sector_3", "sector_4",
    "naics_2digit", "naics_3digit", "primary_naics_encoded", "secondary_naics_encoded",
    "has_multiple_industries",
]

# Binary/categorical flag columns, kept as features but excluded from winsorization
FLAG_COLS = ["Insolvency_flag", "Loss_flag", "Equity_ratio_classification"]

# Columns confirmed 100% empty, dropped outright
FULLY_EMPTY_COLS = ["Fixed_assets/employee", "Revenue/employee"]

# NAICS code for the Finance & Insurance sector
FINANCIAL_NAICS = [52]

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


def setup_environment():
    # Plot styling and output folders
    sns.set_style("whitegrid")
    plt.rcParams["figure.dpi"] = 110
    os.makedirs(PLOT_DIR, exist_ok=True)


def quick_preview(path):
    df = pd.read_parquet(path, engine="pyarrow")

    # Shape of the raw dataset
    print("=" * 60)
    print("SHAPE")
    print("=" * 60)
    print(df.shape)

    # Column names and their data types
    print("\n" + "=" * 60)
    print("COLUMN NAMES & DTYPES")
    print("=" * 60)
    print(df.dtypes.to_string())

    # Quick look at the first few rows
    print("\n" + "=" * 60)
    print("FIRST 5 ROWS")
    print("=" * 60)
    print(df.head())

    # Search for likely target/label columns by keyword
    print("\n" + "=" * 60)
    print("TARGET COLUMN CANDIDATES")
    print("=" * 60)
    candidates = [c for c in df.columns if any(
        k in c.lower() for k in ["label", "target", "distress", "bankrupt", "default"]
    )]
    print(candidates)

    # Columns with the most missing data
    print("\n" + "=" * 60)
    print("MISSING VALUES (top 20 columns by % missing)")
    print("=" * 60)
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    print(missing_pct.head(20).to_string())

    # Summary stats for a sample of numeric columns
    print("\n" + "=" * 60)
    print("NUMERIC SUMMARY STATS (first 10 numeric columns)")
    print("=" * 60)
    numeric_preview_cols = df.select_dtypes(include="number").columns[:10]
    print(df[numeric_preview_cols].describe().to_string())

    # Non-numeric / metadata columns
    print("\n" + "=" * 60)
    print("NON-NUMERIC / METADATA COLUMNS")
    print("=" * 60)
    print(df.select_dtypes(exclude="number").columns.tolist())

    # Memory footprint of the dataframe
    print("\n" + "=" * 60)
    print("MEMORY USAGE")
    print("=" * 60)
    print(f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    return df


def load_data(path):
    log("=" * 70)
    log("PART A - DESCRIPTIVE ANALYSIS")
    log("=" * 70)

    df = pd.read_parquet(path, engine="pyarrow")
    log(f"\nRaw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Fail fast if the expected target column is missing
    if TARGET_COL not in df.columns:
        candidates = [c for c in df.columns if any(
            k in c.lower() for k in ["label", "target", "distress", "bankrupt", "default"]
        )]
        raise ValueError(
            f"TARGET_COL='{TARGET_COL}' not found. Candidates in this file: {candidates}. "
            f"Update TARGET_COL at the top of this script and re-run."
        )

    # Snapshot missingness before any column is dropped, for the later bias check
    missing_snapshot = df.isna()
    target_snapshot = df[TARGET_COL]

    # Drop columns known to be 100% empty
    df = df.drop(columns=[c for c in FULLY_EMPTY_COLS if c in df.columns])

    # Ratio feature columns = numeric columns minus target, ID, and flag columns
    numeric_cols = [
        c for c in df.select_dtypes(include="number").columns
        if c != TARGET_COL and c not in ID_COLS and c not in FLAG_COLS
    ]

    log(f"Target column: {TARGET_COL}")
    log(f"Identifier/metadata columns (excluded from ratio cleaning): {ID_COLS}")
    log(f"Flag/categorical columns (excluded from winsorization): {FLAG_COLS}")
    log(f"Numeric ratio feature columns: {len(numeric_cols)}")

    return df, numeric_cols, missing_snapshot, target_snapshot


def check_missingness_bias(missing_snapshot, target_snapshot, high_missing_cols):
    log("\n" + "-" * 70)
    log("MISSINGNESS BIAS CHECK - dropped / mostly-empty columns vs target")
    log("-" * 70)

    # Columns to check: fully-empty, high-missing, and the near-empty sector columns
    cols_to_check = list(dict.fromkeys(
        FULLY_EMPTY_COLS + high_missing_cols + ["sector_2", "sector_3", "sector_4"]
    ))
    cols_to_check = [c for c in cols_to_check if c in missing_snapshot.columns]

    healthy_mask = target_snapshot == 0
    atrisk_mask = target_snapshot == 1
    healthy_total = healthy_mask.sum()
    atrisk_total = atrisk_mask.sum()

    # For each column, compare missingness rate between healthy and at-risk companies
    bias_rows = []
    for c in cols_to_check:
        healthy_missing = missing_snapshot.loc[healthy_mask, c].sum()
        atrisk_missing = missing_snapshot.loc[atrisk_mask, c].sum()
        healthy_pct = healthy_missing / healthy_total * 100
        atrisk_pct = atrisk_missing / atrisk_total * 100
        bias_rows.append({
            "column": c,
            "healthy_missing_n": int(healthy_missing),
            "healthy_missing_%": round(healthy_pct, 2),
            "atrisk_missing_n": int(atrisk_missing),
            "atrisk_missing_%": round(atrisk_pct, 2),
            "gap_pp": round(atrisk_pct - healthy_pct, 2),
        })

    bias_df = pd.DataFrame(bias_rows).sort_values("gap_pp", key=abs, ascending=False)
    log(bias_df.to_string(index=False))
    bias_df.to_csv(os.path.join(OUT_DIR, "missingness_bias_check.csv"), index=False)


def clean_data(df, numeric_cols, missing_snapshot, target_snapshot):
    log("\n" + "=" * 70)
    log("CLEANING")
    log("=" * 70)

    # Drop exact duplicate rows
    n_before = len(df)
    df = df.drop_duplicates()
    log(f"Duplicates removed: {n_before - len(df):,}")

    # Replace infinite values (from divide-by-zero ratios) with NaN
    inf_count = np.isinf(df[numeric_cols]).sum().sum()
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    log(f"Infinite values replaced with NaN: {inf_count:,}")

    # Drop ratio columns that are more than 60% missing
    missing_pct = df[numeric_cols].isna().mean().sort_values(ascending=False)
    high_missing_cols = missing_pct[missing_pct > 0.60].index.tolist()
    if high_missing_cols:
        df = df.drop(columns=high_missing_cols)
        numeric_cols = [c for c in numeric_cols if c not in high_missing_cols]
    log(f"Columns dropped for >60% missing values: {len(high_missing_cols)}")
    log(f"Remaining missingness (median across numeric cols): "
        f"{missing_pct[missing_pct <= 0.60].median()*100:.2f}%")

    # Check whether the dropped/near-empty columns are biased toward one class
    check_missingness_bias(missing_snapshot, target_snapshot, high_missing_cols)

    # Impute remaining missing ratio values with the column median
    for c in numeric_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    log("Remaining missing numeric values imputed with column median.")

    # Impute missing flag values with the column mode
    for c in FLAG_COLS:
        if c in df.columns and df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode().iloc[0])
    log("Missing values in flag columns imputed with mode.")

    # Winsorize ratio columns at the 1st/99th percentile to control outliers
    for c in numeric_cols:
        lo, hi = df[c].quantile([0.01, 0.99])
        df[c] = df[c].clip(lo, hi)
    log("Numeric features winsorized at 1st/99th percentiles to control extreme outliers.")

    log(f"\nCleaned shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    return df, numeric_cols


def analyze_class_balance(df):
    log("\n" + "=" * 70)
    log("TARGET / CLASS BALANCE")
    log("=" * 70)

    # Count and percentage of each class
    vc = df[TARGET_COL].value_counts()
    vc_pct = df[TARGET_COL].value_counts(normalize=True) * 100
    log(vc.to_string())
    log(vc_pct.round(3).to_string())

    # Bar chart of class counts
    fig, ax = plt.subplots(figsize=(5, 4))
    vc.plot(kind="bar", ax=ax, color=["#2c7fb8", "#d95f0e"])
    ax.set_title("Class Balance: Bankrupt (2-yr ahead) vs Healthy")
    ax.set_xlabel("Class (0 = Healthy, 1 = At Risk)")
    ax.set_ylabel("Number of Company-Years")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "01_class_balance.png"))
    plt.close()


def descriptive_statistics(df, numeric_cols):
    log("\n" + "=" * 70)
    log("DESCRIPTIVE STATISTICS (numeric features)")
    log("=" * 70)

    # Summary stats (count, mean, std, quartiles) for every ratio feature
    desc = df[numeric_cols].describe().T
    log(desc.round(2).to_string())
    desc.to_csv(os.path.join(OUT_DIR, "descriptive_stats.csv"))


def compare_groups(df, numeric_cols):
    log("\n" + "=" * 70)
    log("MEAN FEATURE VALUES: AT-RISK vs HEALTHY COMPANIES")
    log("=" * 70)

    # Mean of each ratio, split by class, ranked by absolute difference
    group_means = df.groupby(TARGET_COL)[numeric_cols].mean().T
    if 0 in group_means.columns and 1 in group_means.columns:
        group_means.columns = ["Healthy_mean", "AtRisk_mean"]
    group_means["abs_diff"] = (group_means.iloc[:, 0] - group_means.iloc[:, 1]).abs()
    top_diff = group_means.sort_values("abs_diff", ascending=False).head(15)
    log(top_diff.round(3).to_string())
    group_means.to_csv(os.path.join(OUT_DIR, "group_means_comparison.csv"))

    # Boxplots for the top 8 most differentiating features
    top8 = top_diff.head(8).index.tolist()
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.flatten(), top8):
        sns.boxplot(data=df, x=TARGET_COL, y=col, ax=ax, showfliers=False,
                    palette=["#2c7fb8", "#d95f0e"])
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
    plt.suptitle("Top 8 Most Differentiating Financial Ratios: Healthy vs At-Risk", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_top_features_boxplots.png"), bbox_inches="tight")
    plt.close()


def correlation_analysis(df, numeric_cols):
    log("\n" + "=" * 70)
    log("CORRELATION ANALYSIS")
    log("=" * 70)

    # Correlate every ratio feature with the target
    full_target_corr = df[numeric_cols + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL)

    # Heatmap of the 20 features most correlated with the target (by absolute value)
    top_corr_cols = full_target_corr.abs().sort_values(ascending=False).head(20).index.tolist()
    corr = df[top_corr_cols + [TARGET_COL]].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation Heatmap: Top 20 Features MOST Correlated with Target")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "03_correlation_heatmap.png"))
    plt.close()

    # Report top positive and negative correlations separately
    target_corr_sorted = full_target_corr.sort_values(ascending=False)
    log("Top 10 POSITIVE correlations with target (higher value -> higher bankruptcy risk):")
    log(target_corr_sorted.head(10).round(4).to_string())

    log("\nTop 10 NEGATIVE correlations with target (higher value -> lower bankruptcy risk):")
    log(target_corr_sorted.tail(10).sort_values().round(4).to_string())

    max_abs_corr = full_target_corr.abs().max()
    log(f"\nMax absolute correlation with target: {max_abs_corr:.3f}")


def trend_over_time(df):
    year_col = "year"
    if year_col not in df.columns:
        return

    log("\n" + "=" * 70)
    log(f"TREND OVER TIME (using column '{year_col}')")
    log("=" * 70)

    # Bankruptcy rate per year
    trend = df.groupby(year_col)[TARGET_COL].mean() * 100
    log(trend.round(3).to_string())

    # Line plot of the yearly trend
    fig, ax = plt.subplots(figsize=(9, 4.5))
    trend.plot(marker="o", ax=ax, color="#d95f0e")
    ax.set_title("Bankruptcy Rate (2-yr ahead) Over Time")
    ax.set_ylabel("% of companies flagged at risk")
    ax.set_xlabel(year_col)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "04_trend_over_time.png"))
    plt.close()


def sector_breakdown(df):
    sector_col = "naics_2digit"
    if sector_col not in df.columns:
        return df

    log("\n" + "=" * 70)
    log(f"BANKRUPTCY RATE BY SECTOR (using column '{sector_col}')")
    log("=" * 70)

    sector_rate = (df.groupby(sector_col)[TARGET_COL].mean() * 100) \
        .sort_values(ascending=False).head(15)
    log(sector_rate.round(3).to_string())

    # Horizontal bar chart of the riskiest sectors
    fig, ax = plt.subplots(figsize=(9, 6))
    sector_rate.plot(kind="barh", ax=ax, color="#2c7fb8")
    ax.set_xlabel("% flagged at risk")
    ax.set_title("Top 15 Highest-Risk Sectors")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_sector_risk.png"))
    plt.close()

    # Flag financial-sector companies (NAICS 52) and compare their risk rate
    df["is_financial_sector"] = df[sector_col].isin(FINANCIAL_NAICS)
    n_financial = df["is_financial_sector"].sum()
    log(f"\nCompanies flagged as financial-sector (NAICS {FINANCIAL_NAICS}): "
        f"{n_financial:,} company-years ({n_financial/len(df)*100:.3f}% of data)")

    if n_financial > 0:
        fin_compare = df.groupby("is_financial_sector")[TARGET_COL].agg(["mean", "size"])
        fin_compare["mean"] = (fin_compare["mean"] * 100).round(3)
        fin_compare.columns = ["bankruptcy_rate_%", "n_company_years"]
        fin_compare.index = ["Non-financial", "Financial"]
        log("\nBankruptcy rate: financial vs non-financial companies:")
        log(fin_compare.to_string())

    return df


def qualitative_features_analysis(df):
    log("\n" + "=" * 70)
    log("NON-RATIO / QUALITATIVE FEATURES vs BANKRUPTCY")
    log("=" * 70)

    # Bankruptcy rate grouped by each non-ratio field
    for col in ["country", "legal_form", "number_of_employees"]:
        if col in df.columns:
            rate = (df.groupby(col)[TARGET_COL].mean() * 100).sort_values(ascending=False)
            n = df.groupby(col)[TARGET_COL].size()
            summary = pd.DataFrame({"bankruptcy_rate_%": rate.round(3), "n_company_years": n})
            log(f"\nBankruptcy rate by '{col}':")
            log(summary.to_string())

    # Derive company age from incorporation year, if the column looks like a plain year
    if "incorporation_date_1" in df.columns and "year" in df.columns:
        inc = df["incorporation_date_1"]
        if inc.dropna().between(1850, 2025).mean() > 0.9:
            df["company_age"] = (df["year"] - inc).clip(lower=0)
            age_bins = pd.cut(df["company_age"], bins=[-1, 2, 5, 10, 20, 200],
                               labels=["0-2y", "3-5y", "6-10y", "11-20y", "20y+"])
            age_rate = df.groupby(age_bins, observed=True)[TARGET_COL].mean() * 100
            log("\nBankruptcy rate by company age bucket:")
            log(age_rate.round(3).to_string())

    return df


def panel_structure_analysis(df):
    log("\n" + "=" * 70)
    log("PANEL DATA STRUCTURE")
    log("=" * 70)

    # Basic panel stats: how many companies, how many years each
    if "company" in df.columns:
        years_per_company = df.groupby("company")[TARGET_COL].size()
        log(f"Unique companies: {df['company'].nunique():,}")
        log(f"Total company-year rows: {len(df):,}")
        log(f"Average years of history per company: {years_per_company.mean():.2f}")
        log(f"Companies with only 1 year of data: {(years_per_company == 1).sum():,} "
            f"({(years_per_company == 1).mean()*100:.1f}%)")

        # Example panel feature: year-over-year change in a key ratio, within each company
        if "year" in df.columns:
            df = df.sort_values(["company", "year"])
            key_ratio = "Working_capital/total_assets"
            if key_ratio in df.columns:
                df[f"{key_ratio}_yoy_change"] = df.groupby("company")[key_ratio].diff()
                n_valid = df[f"{key_ratio}_yoy_change"].notna().sum()
                log(f"\nExample panel feature added: '{key_ratio}_yoy_change' (this year's "
                    f"value minus last year's, within the same company). Non-missing for "
                    f"{n_valid:,} rows (a company's first observed year has no prior year, "
                    f"so it stays NaN there).")

    return df


def unsupervised_exploration(df, numeric_cols):
    log("\n" + "=" * 70)
    log("UNSUPERVISED EXPLORATION: PCA & K-MEANS")
    log("=" * 70)

    # Subsample for speed - unsupervised methods on ~1M rows are slow to plot/read
    sample_n = min(50_000, len(df))
    sample_df = df.sample(sample_n, random_state=42).copy()

    # Scale features before PCA/K-Means (both are distance-based)
    X = sample_df[numeric_cols].values
    X_scaled = StandardScaler().fit_transform(X)

    # Reduce to 2 components and plot, colored by the real label (not used for fitting)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    log(f"PCA: first 2 components explain {pca.explained_variance_ratio_.sum()*100:.1f}% "
        f"of total variance across the {len(numeric_cols)} ratio features.")

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = sample_df[TARGET_COL].map({0: "#2c7fb8", 1: "#d95f0e"})
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, s=5, alpha=0.4)
    ax.set_title("PCA (2 components), colored by actual label (orange = at-risk)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "08_pca_scatter.png"))
    plt.close()

    # Cluster companies without using the label, then check risk rate per cluster
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    sample_df["cluster"] = kmeans.fit_predict(X_scaled)
    cluster_rate = (sample_df.groupby("cluster")[TARGET_COL].mean() * 100).round(3)
    cluster_size = sample_df.groupby("cluster")[TARGET_COL].size()
    log("\nK-Means (k=4) cluster sizes and bankruptcy rate per cluster:")
    log(pd.DataFrame({"n_company_years": cluster_size, "bankruptcy_rate_%": cluster_rate}).to_string())


def save_outputs(df):
    # Persist the cleaned dataset for use in Part B modeling
    df.to_parquet(os.path.join(OUT_DIR, "cleaned_data.parquet"), index=False)
    log("\n" + "=" * 70)
    log(f"Cleaned dataset saved to: {os.path.join(OUT_DIR, 'cleaned_data.parquet')}")
    log(f"Plots saved to: {PLOT_DIR}/")
    log("=" * 70)

    # Write the full console log to a text file
    with open(os.path.join(OUT_DIR, "eda_summary.txt"), "w") as f:
        f.write("\n".join(log_lines))

    print(f"\nAll done {os.path.join(OUT_DIR, 'eda_summary.txt')}")


def main():
    setup_environment()

    # Load and clean the raw dataset
    df, numeric_cols, missing_snapshot, target_snapshot = load_data(DATA_PATH)
    df, numeric_cols = clean_data(df, numeric_cols, missing_snapshot, target_snapshot)

    # Core descriptive analysis
    analyze_class_balance(df)
    descriptive_statistics(df, numeric_cols)
    compare_groups(df, numeric_cols)
    correlation_analysis(df, numeric_cols)
    trend_over_time(df)

    # Extended analysis: sector/financial split, qualitative features, panel structure
    df = sector_breakdown(df)
    df = qualitative_features_analysis(df)
    df = panel_structure_analysis(df)

    # Unsupervised exploration and final save
    unsupervised_exploration(df, numeric_cols)
    save_outputs(df)


if __name__ == "__main__":
    main()
