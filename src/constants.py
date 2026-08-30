from __future__ import annotations

import gc
import os
from typing import Dict, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
SUMMARY_DIR = os.path.join(PROJECT_ROOT, "output_summary")

PRIMARY_HORIZON = "h2"
SECONDARY_HORIZON = "h3"
HORIZONS: Tuple[str, ...] = (PRIMARY_HORIZON, SECONDARY_HORIZON)

HORIZON_LABELS: Dict[str, str] = {
    "h1": "same-year (0y ahead)",
    "h2": "1-year-ahead",
    "h3": "2-year-ahead",
    "h4": "3-year-ahead",
    "h5": "4-year-ahead",
    "h6": "5-year-ahead",
}

TARGET_COL = "main_label"
GROUP_COL = "company"
YEAR_COL = "year"
SECTOR_COL = "naics_2digit"
CAT_FEATURE_COLS: Sequence[str] = ("country", "legal_form")

ID_COLS: Sequence[str] = (
    "num",
    "emis_id",
    "company",
    "industry",
    "link",
    "country",
    "year",
    "state",
    "legal_form",
    "operational_status",
    "incorporation_date_1",
    "incorporation_date_2",
    "sector_1",
    "sector_2",
    "sector_3",
    "sector_4",
    "naics_2digit",
    "naics_3digit",
    "primary_naics_encoded",
    "secondary_naics_encoded",
    "has_multiple_industries",
)

FLAG_COLS: Sequence[str] = (
    "Insolvency_flag",
    "Loss_flag",
    "Equity_ratio_classification",
)

STORY_RATIO_COLS: Sequence[str] = (
    "Current_assets/short_term_liabilities",
    "Equity/total_assets",
    "EBIT/total_assets",
    "Working_capital/total_assets",
    "EBITDA/total_assets",
)

FULLY_EMPTY_COLS: Sequence[str] = (
    "Fixed_assets/employee",
    "Revenue/employee",
)

NON_FEATURE_COLS = frozenset(
    {
        TARGET_COL,
        GROUP_COL,
        "num",
        "emis_id",
        "industry",
        "link",
        "year",
        "state",
        "operational_status",
        "incorporation_date_1",
        "incorporation_date_2",
        "sector_1",
        "sector_2",
        "sector_3",
        "sector_4",
        "naics_2digit",
        "naics_3digit",
        "primary_naics_encoded",
        "secondary_naics_encoded",
        "has_multiple_industries",
    }
)

FINANCIAL_NAICS: Sequence[int] = (52,)

MISSING_COL_DROP_THRESHOLD = 0.6
WINSOR_LOWER_Q = 0.01
WINSOR_UPPER_Q = 0.99

EDA_UNSUPERVISED_SAMPLE_N = 20_000
EDA_PLOT_SAMPLE_N = 30_000
EDA_KMEANS_CLUSTERS = 4
PLOT_DPI = 100
PANEL_KEY_RATIO = "Working_capital/total_assets"

PANEL_CORE_RATIOS: Sequence[str] = (
    "Equity/total_assets",
    "Current_assets/short_term_liabilities",
    "Working_capital/total_assets",
    "EBIT/total_assets",
    "EBITDA/total_assets",
    "Total_liabilities/total_assets",
    "Net_profit/total_assets",
    "Equity/total_liabilities",
    "Current_liabilities/equity",
    "Current_liabilities/current_assets",
    "Net_profit/equity",
    "Working_capital/total_liabilities",
    "Equity-share_capital/fixed_assets",
    "Cash/total_assets",
)

MISSING_INDICATOR_THRESHOLD = 0.25

ADD_PEER_RELATIVE_FEATURES = True
PEER_STATS_TRAIN_ONLY = True

ADD_LAG2_FEATURES = True

ADD_ALTMAN_FEATURE = True

ADD_KMEANS_FEATURES = True
KMEANS_N_CLUSTERS = 8
KMEANS_FEATURE_SAMPLE = 60_000

ADD_TREE_ENSEMBLE = True

FEATURE_DTYPE = "float32"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_FRACTION_OF_TRAIN = 0.2
N_OUTER_SPLITS = 3
EXCLUDE_FINANCIAL_SECTOR = False

USE_TIME_FORWARD_SPLIT = True

DROP_ZERO_POSITIVE_YEARS = True

N_JOBS = int(os.environ.get("N_JOBS", "1"))

TREE_N_JOBS = int(os.environ.get("TREE_N_JOBS", "2"))
CV_FOLDS = 3
LR_N_ITER = 4
RF_N_ITER = 4
XGB_N_ITER = 8

TUNE_MAX_ROWS = int(os.environ.get("TUNE_MAX_ROWS", "120000"))

TABPFN_MAX_CONTEXT_ROWS = 5000
TABPFN_MAX_FEATURES = 80

TABPFN_MAJORITY_POOL = 25_000
DENOISING_NOISE_STD = 0.1

AE_EPOCHS = 12
AE_BATCH_SIZE = 1024
AE_BOTTLENECK = 16
AE_HIDDEN = 64
AE_LR = 1e-3

AE_MAX_TRAIN_ROWS = 40_000

AE_SCORE_MODES: Tuple[str, ...] = ("mean_mse", "weighted_mse", "block_max")

AE_SOLVENCY_FEATURES: Sequence[str] = (
    "Equity/total_assets",
    "Equity/total_liabilities",
    "Total_liabilities/total_assets",
    "Equity-share_capital/fixed_assets",
    "Short_term_liabilities/total_assets",
    "Insolvency_flag",
)
AE_LIQUIDITY_FEATURES: Sequence[str] = (
    "Current_assets/short_term_liabilities",
    "Current_assets-inventories/short_term_liabilities",
    "Working_capital/total_assets",
    "Working_capital/total_liabilities",
    "Cash/total_assets",
    "Current_liabilities/current_assets",
)
AE_PROFITABILITY_FEATURES: Sequence[str] = (
    "EBIT/total_assets",
    "EBITDA/total_assets",
    "Net_profit/total_assets",
    "Net_profit/equity",
    "Gross_profit/total_assets",
    "EBIT/total_operating_revenue",
)

AE_WEIGHT_SOLVENCY = 5.0
AE_WEIGHT_LIQUIDITY = 4.0
AE_WEIGHT_PROFIT = 3.0
AE_WEIGHT_DEFAULT = 1.0

RF_N_ESTIMATORS = (100, 200)
RF_MAX_DEPTH = (6, 10)

XGB_N_ESTIMATORS = (200, 400)
XGB_MAX_DEPTH = (3, 5, 6)
XGB_EARLY_STOPPING_ROUNDS = 40
XGB_MIN_CHILD_WEIGHT = (1, 5, 10)
XGB_REG_LAMBDA = (1.0, 5.0)
XGB_LEARNING_RATE = (0.03, 0.05, 0.1)

THRESHOLD_PERCENTILE_START = 50
THRESHOLD_PERCENTILE_STOP = 100
THRESHOLD_PERCENTILE_STEP = 2
FEATURE_IMPORTANCE_TOP_N = 15

PRECISION_AT_K: Tuple[int, ...] = (100, 200, 500)

RUN_FLAG_ABLATION = True

APPLY_TRAIN_WINSOR = True

ALTMAN_RATIO_COLS: Sequence[str] = (
    "Working_capital/total_assets",
    "Retained_profit/total_assets",
    "EBIT/total_assets",
    "Equity/total_liabilities",
    "Total_operating_revenue/total_assets",
)
ALTMAN_COEFFS: Sequence[float] = (1.2, 1.4, 3.3, 0.6, 1.0)
ALTMAN_CUTOFF = 1.81

def horizon_label(horizon: str) -> str:
    return HORIZON_LABELS.get(horizon, horizon)

def horizon_role(horizon: str) -> str:
    if horizon == PRIMARY_HORIZON:
        return "PRIMARY"
    if horizon == SECONDARY_HORIZON:
        return "SECONDARY"
    return "OTHER"

def raw_data_path(horizon: str) -> str:
    return os.path.join(RAW_DATA_DIR, f"company_years_{horizon}.parquet")

def out_dir(horizon: str) -> str:
    return os.path.join(PROJECT_ROOT, f"output_{horizon}")

def eda_plot_dir(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "eda_plots")

def cleaned_data_path(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "cleaned_data.parquet")

def model_plot_dir(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "model_plots")

def model_comparison_path(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "model_comparison.csv")

def combined_model_comparison_path() -> str:
    return os.path.join(SUMMARY_DIR, "model_comparison_h2_h3.csv")

def precision_at_k_path(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "precision_at_k.csv")

def ablation_comparison_path(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "flag_ablation_comparison.csv")

def ae_score_comparison_path(horizon: str) -> str:
    return os.path.join(out_dir(horizon), "ae_score_mode_comparison.csv")

def free_memory() -> None:

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
