import os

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
from tabpfn import TabPFNClassifier

# Input comes from bankruptcy_eda.py's saved output
HORIZON = "h2"  # "h2" = 1-year-ahead, "h3" = 2-year-ahead - keep in sync with bankruptcy_eda.py
OUT_DIR = f"output_{HORIZON}"
DATA_PATH = os.path.join(OUT_DIR, "cleaned_data.parquet")
MODEL_PLOT_DIR = os.path.join(OUT_DIR, "model_plots")

TARGET_COL = "main_label"
GROUP_COL = "company"
RANDOM_STATE = 42

# TabPFN can't take the full dataset as context - cap rows and features
TABPFN_MAX_CONTEXT_ROWS = 8000
TABPFN_MAX_FEATURES = 100

# Std-dev of noise added during denoising-autoencoder training (0.0 = vanilla autoencoder)
DENOISING_NOISE_STD = 0.1

# Repeated company-grouped splits used for the final mean +/- std comparison
N_OUTER_SPLITS = 3

# Set True to drop NAICS 52 (finance/insurance) companies before modeling
EXCLUDE_FINANCIAL_SECTOR = False

# Columns that are identifiers/metadata, not model features
NON_FEATURE_COLS = {
    TARGET_COL, GROUP_COL, "num", "emis_id", "industry", "link", "year",
    "state", "operational_status", "incorporation_date_1", "incorporation_date_2",
    "sector_1", "sector_2", "sector_3", "sector_4", "naics_2digit", "naics_3digit",
    "primary_naics_encoded", "secondary_naics_encoded", "has_multiple_industries",
}


def setup_environment():
    os.makedirs(MODEL_PLOT_DIR, exist_ok=True)
    torch.manual_seed(RANDOM_STATE)
    # Clear the hyperparameter log so re-runs don't append duplicate entries
    open(os.path.join(OUT_DIR, "best_hyperparameters.txt"), "w").close()


def load_cleaned_data(path):
    # Load the already-cleaned dataset produced by bankruptcy_eda.py
    df = pd.read_parquet(path, engine="pyarrow")
    if EXCLUDE_FINANCIAL_SECTOR and "is_financial_sector" in df.columns:
        df = df[~df["is_financial_sector"]].reset_index(drop=True)
    return df


def build_feature_matrix(df):
    # One-hot encode the qualitative fields (country, legal form) so they can be used as features
    cat_cols = [c for c in ["country", "legal_form"] if c in df.columns]
    df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Every remaining numeric/boolean column becomes a feature, except identifiers
    feature_cols = [
        c for c in df_enc.select_dtypes(include=["number", "bool"]).columns
        if c not in NON_FEATURE_COLS
    ]

    X = df_enc[feature_cols].astype(float)
    y = df_enc[TARGET_COL].astype(int)
    groups = df[GROUP_COL] if GROUP_COL in df.columns else pd.Series(range(len(df)))

    return X, y, groups, feature_cols


def group_split(X, y, groups, test_size=0.2, random_state=RANDOM_STATE):
    # Split by company so the same company never appears in both train and test
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return (
        X.iloc[train_idx], X.iloc[test_idx],
        y.iloc[train_idx], y.iloc[test_idx],
        groups.iloc[train_idx], groups.iloc[test_idx],
    )


def evaluate_predictions(y_true, y_pred, y_score, model_name):
    # Standard metric set used to compare every model on equal footing
    return {
        "model": model_name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def find_best_threshold(y_true, scores):
    # Sweep score thresholds and keep the one maximizing F1
    best_f1, best_thresh = -1, float(np.median(scores))
    for t in np.percentile(scores, np.arange(50, 100, 1)):
        preds = (scores >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return best_thresh


def fit_predict_with_threshold(model, X_train, y_train, X_test):
    # Generic sklearn-style runner: refit on a train subset, calibrate the F1-optimal
    # threshold on a held-out validation slice, then apply that threshold to the test set.
    # Used for every sklearn model so no model gets an unfair default 0.5 cutoff.
    val_size = int(0.2 * len(X_train))
    X_fit, X_val = X_train.iloc[:-val_size], X_train.iloc[-val_size:]
    y_fit, y_val = y_train.iloc[:-val_size], y_train.iloc[-val_size:]

    model.fit(X_fit, y_fit)
    val_scores = model.predict_proba(X_val)[:, 1]
    threshold = find_best_threshold(y_val, val_scores)

    test_scores = model.predict_proba(X_test)[:, 1]
    y_pred = (test_scores >= threshold).astype(int)
    return y_pred, test_scores


def log_best_params(model_name, params):
    # Persist tuned hyperparameters so results are reproducible and reportable
    print(f"{model_name} best hyperparameters: {params}")
    with open(os.path.join(OUT_DIR, "best_hyperparameters.txt"), "a") as f:
        f.write(f"{model_name}: {params}\n")


def altman_zscore_model(X_subset):
    # Classical baseline: the literature-standard Altman (1968) cutoff (Z < 1.81),
    # deliberately NOT re-tuned - the point of this baseline is the original published rule.
    required = [
        "Working_capital/total_assets", "Retained_profit/total_assets",
        "EBIT/total_assets", "Equity/total_liabilities",
        "Total_operating_revenue/total_assets",
    ]
    if any(c not in X_subset.columns for c in required):
        return None

    z = (
        1.2 * X_subset[required[0]] + 1.4 * X_subset[required[1]]
        + 3.3 * X_subset[required[2]] + 0.6 * X_subset[required[3]]
        + 1.0 * X_subset[required[4]]
    )
    y_pred = (z < 1.81).astype(int)
    y_score = -z  # lower Z = higher risk, invert so higher score = higher risk
    return y_pred, y_score


def tune_logistic_regression(X_train, y_train, groups_train):
    # Scaling lives INSIDE the pipeline, since LR's regularization is scale-sensitive
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    param_grid = {
        "clf__C": [0.01, 0.1, 1, 10],
        "clf__penalty": ["l2"],
        "clf__class_weight": ["balanced"],
    }
    cv = GroupKFold(n_splits=3)
    search = RandomizedSearchCV(
        pipeline, param_grid, n_iter=4, scoring="average_precision",
        cv=cv, random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train, groups=groups_train)
    log_best_params("Logistic Regression", search.best_params_)
    return search.best_estimator_


def tune_random_forest(X_train, y_train, groups_train):
    # class_weight='balanced' compensates for the severe imbalance instead of resampling
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [6, 10, None],
        "min_samples_leaf": [1, 5, 20],
        "class_weight": ["balanced"],
    }
    cv = GroupKFold(n_splits=3)
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid, n_iter=6, scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train, groups=groups_train)
    log_best_params("Random Forest", search.best_params_)
    return search.best_estimator_


def tune_xgboost(X_train, y_train, groups_train):
    # scale_pos_weight is XGBoost's built-in imbalance correction
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 1.0],
        "scale_pos_weight": [pos_weight],
    }
    cv = GroupKFold(n_splits=3)
    search = RandomizedSearchCV(
        xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
        param_grid, n_iter=6, scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train, groups=groups_train)
    log_best_params("XGBoost", search.best_params_)
    return search.best_estimator_


class Autoencoder(nn.Module):
    # Small feedforward autoencoder: compress a company's ratio profile, then reconstruct it
    def __init__(self, input_dim, bottleneck=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, bottleneck), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 64), nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(X_train_healthy, epochs=20, batch_size=512, noise_std=0.0):
    # Train only on HEALTHY companies, so the model learns what "normal" looks like.
    # noise_std=0.0 -> vanilla autoencoder. noise_std>0.0 -> denoising autoencoder:
    # the model sees a noisy input but must still reconstruct the CLEAN original.
    model = Autoencoder(input_dim=X_train_healthy.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    X_tensor = torch.tensor(X_train_healthy, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tensor), batch_size=batch_size, shuffle=True
    )

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            noisy_batch = batch + noise_std * torch.randn_like(batch) if noise_std > 0 else batch
            reconstruction = model(noisy_batch)
            loss = loss_fn(reconstruction, batch)
            loss.backward()
            optimizer.step()

    return model


def autoencoder_reconstruction_error(model, X):
    # Per-row reconstruction error becomes the anomaly / risk score
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32)
        reconstruction = model(X_tensor)
        error = ((reconstruction - X_tensor) ** 2).mean(dim=1).numpy()
    return error


def run_autoencoder_pipeline(X_train, y_train, X_test, noise_std=0.0):
    # Scale features (autoencoders are distance/magnitude sensitive)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Hold out a validation slice from train to pick the error threshold
    val_size = int(0.2 * len(X_train_scaled))
    X_val_scaled, y_val = X_train_scaled[-val_size:], y_train.iloc[-val_size:]
    X_fit_scaled, y_fit = X_train_scaled[:-val_size], y_train.iloc[:-val_size]

    # Fit only on the healthy companies in the training portion
    healthy_mask = (y_fit == 0).values
    model = train_autoencoder(X_fit_scaled[healthy_mask], noise_std=noise_std)

    # Calibrate the risk threshold on the validation slice, then score the test set
    val_scores = autoencoder_reconstruction_error(model, X_val_scaled)
    threshold = find_best_threshold(y_val, val_scores)

    test_scores = autoencoder_reconstruction_error(model, X_test_scaled)
    y_pred = (test_scores >= threshold).astype(int)

    return y_pred, test_scores


def select_top_features_by_correlation(X, y, max_features):
    # TabPFN caps input dimensionality - keep only the most target-relevant columns
    if X.shape[1] <= max_features:
        return X.columns.tolist()
    corr = X.corrwith(y).abs().sort_values(ascending=False)
    return corr.head(max_features).index.tolist()


def build_prototype_context(X_majority, y_majority, X_minority, y_minority, max_context_rows, random_state):
    # Keep all minority (bankrupt) rows - they're rare and every one matters
    n_minority = len(X_minority)
    n_majority_keep = max(max_context_rows - n_minority, n_minority)

    if len(X_majority) > n_majority_keep:
        # Cluster the majority class and keep the row closest to each cluster centroid -
        # a smarter downsample than random rows, since it preserves the shape of the "healthy" distribution
        kmeans = MiniBatchKMeans(n_clusters=n_majority_keep, random_state=random_state, n_init=3)
        kmeans.fit(X_majority)
        distances = kmeans.transform(X_majority)
        nearest_idx = distances.argmin(axis=0)
        X_majority_proto = X_majority.iloc[nearest_idx]
        y_majority_proto = y_majority.iloc[nearest_idx]
    else:
        X_majority_proto, y_majority_proto = X_majority, y_majority

    X_context = pd.concat([X_majority_proto, X_minority])
    y_context = pd.concat([y_majority_proto, y_minority])
    return X_context, y_context


def run_tabpfn_pipeline(X_train, y_train, X_test, max_context_rows=TABPFN_MAX_CONTEXT_ROWS,
                         max_features=TABPFN_MAX_FEATURES, random_state=RANDOM_STATE):
    # Reduce to the most relevant features first (TabPFN also caps feature count)
    feature_subset = select_top_features_by_correlation(X_train, y_train, max_features)

    # Hold out a validation slice from train to calibrate the classification threshold
    val_size = int(0.2 * len(X_train))
    X_val, y_val = X_train.iloc[-val_size:][feature_subset], y_train.iloc[-val_size:]
    X_fit, y_fit = X_train.iloc[:-val_size][feature_subset], y_train.iloc[:-val_size]

    # Build a compact, class-balanced context via prototype undersampling of the majority class
    X_majority, y_majority = X_fit[y_fit == 0], y_fit[y_fit == 0]
    X_minority, y_minority = X_fit[y_fit == 1], y_fit[y_fit == 1]
    X_context, y_context = build_prototype_context(
        X_majority, y_majority, X_minority, y_minority, max_context_rows, random_state
    )

    # TabPFN does in-context learning - no traditional training loop needed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = TabPFNClassifier(device=device)
    clf.fit(X_context.values, y_context.values)

    val_scores = clf.predict_proba(X_val.values)[:, 1]
    threshold = find_best_threshold(y_val, val_scores)

    test_scores = clf.predict_proba(X_test[feature_subset].values)[:, 1]
    y_pred = (test_scores >= threshold).astype(int)

    return y_pred, test_scores


def print_confusion_matrix(y_true, y_pred, model_name):
    # Raw TP/FP/TN/FN counts - more concrete for a business audience than F1 alone
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"{model_name}: TP={tp} FN={fn} FP={fp} TN={tn}")
    return {"model": model_name, "TP": tp, "FN": fn, "FP": fp, "TN": tn}


def plot_pr_curves(pr_curve_data):
    # Overlay every model's Precision-Recall curve on one plot - more honest than ROC under imbalance
    fig, ax = plt.subplots(figsize=(8, 6))
    for model_name, y_true, y_score in pr_curve_data:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ax.plot(recall, precision, label=model_name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (canonical test split)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_PLOT_DIR, "pr_curves.png"))
    plt.close()


def plot_feature_importance(model, feature_cols, model_name, top_n=15):
    # Only tree-based models expose feature_importances_
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return

    imp_series = pd.Series(importances, index=feature_cols).sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    imp_series.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(f"{model_name}: Top {top_n} Feature Importances")
    plt.tight_layout()
    fname = f"feature_importance_{model_name.lower().replace(' ', '_')}"
    plt.savefig(os.path.join(MODEL_PLOT_DIR, f"{fname}.png"))
    plt.close()
    imp_series.to_csv(os.path.join(OUT_DIR, f"{fname}.csv"))


def aggregate_metrics(metrics_list, model_name):
    # Mean and std of each metric across the repeated outer splits
    df = pd.DataFrame(metrics_list)
    agg = {"model": model_name}
    for col in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        agg[f"{col}_mean"] = df[col].mean()
        agg[f"{col}_std"] = df[col].std()
    return agg


def evaluate_across_splits(run_fn, X, y, groups, model_name, n_repeats=N_OUTER_SPLITS):
    # Refit/re-evaluate across several company-grouped splits to check result stability,
    # rather than trusting a single lucky (or unlucky) train-test split.
    metrics_list = []
    for i in range(n_repeats):
        X_train, X_test, y_train, y_test, _, _ = group_split(X, y, groups, random_state=RANDOM_STATE + i)
        y_pred, y_score = run_fn(X_train, y_train, X_test)
        metrics_list.append(evaluate_predictions(y_test, y_pred, y_score, model_name))
    return aggregate_metrics(metrics_list, model_name)


def plot_metric_comparison(results_df):
    # Grouped bar chart with error bars showing mean +/- std for each metric
    metrics = ["f1_mean", "roc_auc_mean", "pr_auc_mean"]
    errors = ["f1_std", "roc_auc_std", "pr_auc_std"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    width = 0.25
    for i, (m, e) in enumerate(zip(metrics, errors)):
        ax.bar(x + i * width, results_df[m], width, yerr=results_df[e],
               label=m.replace("_mean", ""), capsize=3)
    ax.set_xticks(x + width)
    ax.set_xticklabels(results_df["model"], rotation=20)
    ax.set_ylabel("Score")
    ax.set_title(f"Model Comparison: mean +/- std across {N_OUTER_SPLITS} splits")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_PLOT_DIR, "model_comparison.png"))
    plt.close()


def main():
    setup_environment()

    # Load the cleaned data and build the model-ready feature matrix
    df = load_cleaned_data(DATA_PATH)
    X, y, groups, feature_cols = build_feature_matrix(df)

    # Canonical split: used for hyperparameter tuning and single-split diagnostics
    X_train, X_test, y_train, y_test, groups_train, groups_test = group_split(X, y, groups)

    # --- Hyperparameter tuning (once, on the canonical split) ---
    logreg_template = tune_logistic_regression(X_train, y_train, groups_train)
    rf_template = tune_random_forest(X_train, y_train, groups_train)
    xgb_template = tune_xgboost(X_train, y_train, groups_train)

    # --- Canonical-split diagnostics: confusion matrices, PR curves, feature importance ---
    confusion_rows = []
    pr_curve_data = []

    z_result = altman_zscore_model(X_test)
    if z_result is not None:
        y_pred_z, y_score_z = z_result
        confusion_rows.append(print_confusion_matrix(y_test, y_pred_z, "Altman Z-score"))
        pr_curve_data.append(("Altman Z-score", y_test, y_score_z))

    y_pred_lr, y_score_lr = fit_predict_with_threshold(clone(logreg_template), X_train, y_train, X_test)
    confusion_rows.append(print_confusion_matrix(y_test, y_pred_lr, "Logistic Regression"))
    pr_curve_data.append(("Logistic Regression", y_test, y_score_lr))

    y_pred_rf, y_score_rf = fit_predict_with_threshold(clone(rf_template), X_train, y_train, X_test)
    confusion_rows.append(print_confusion_matrix(y_test, y_pred_rf, "Random Forest"))
    pr_curve_data.append(("Random Forest", y_test, y_score_rf))
    plot_feature_importance(rf_template, feature_cols, "Random Forest")

    y_pred_xgb, y_score_xgb = fit_predict_with_threshold(clone(xgb_template), X_train, y_train, X_test)
    confusion_rows.append(print_confusion_matrix(y_test, y_pred_xgb, "XGBoost"))
    pr_curve_data.append(("XGBoost", y_test, y_score_xgb))
    plot_feature_importance(xgb_template, feature_cols, "XGBoost")

    y_pred_ae, y_score_ae = run_autoencoder_pipeline(X_train, y_train, X_test)
    confusion_rows.append(print_confusion_matrix(y_test, y_pred_ae, "Autoencoder"))
    pr_curve_data.append(("Autoencoder", y_test, y_score_ae))

    y_pred_dae, y_score_dae = run_autoencoder_pipeline(X_train, y_train, X_test, noise_std=DENOISING_NOISE_STD)
    confusion_rows.append(print_confusion_matrix(y_test, y_pred_dae, "Denoising Autoencoder"))
    pr_curve_data.append(("Denoising Autoencoder", y_test, y_score_dae))

    y_pred_tabpfn, y_score_tabpfn = run_tabpfn_pipeline(X_train, y_train, X_test)
    confusion_rows.append(print_confusion_matrix(y_test, y_pred_tabpfn, "TabPFN"))
    pr_curve_data.append(("TabPFN", y_test, y_score_tabpfn))

    pd.DataFrame(confusion_rows).to_csv(os.path.join(OUT_DIR, "confusion_matrices.csv"), index=False)
    plot_pr_curves(pr_curve_data)

    # --- Repeated-split stability check: mean +/- std across N_OUTER_SPLITS ---
    stability_results = [
        evaluate_across_splits(
            lambda Xtr, ytr, Xte: altman_zscore_model(Xte), X, y, groups, "Altman Z-score"
        ),
        evaluate_across_splits(
            lambda Xtr, ytr, Xte: fit_predict_with_threshold(clone(logreg_template), Xtr, ytr, Xte),
            X, y, groups, "Logistic Regression",
        ),
        evaluate_across_splits(
            lambda Xtr, ytr, Xte: fit_predict_with_threshold(clone(rf_template), Xtr, ytr, Xte),
            X, y, groups, "Random Forest",
        ),
        evaluate_across_splits(
            lambda Xtr, ytr, Xte: fit_predict_with_threshold(clone(xgb_template), Xtr, ytr, Xte),
            X, y, groups, "XGBoost",
        ),
        evaluate_across_splits(run_autoencoder_pipeline, X, y, groups, "Autoencoder"),
        evaluate_across_splits(
            lambda Xtr, ytr, Xte: run_autoencoder_pipeline(Xtr, ytr, Xte, noise_std=DENOISING_NOISE_STD),
            X, y, groups, "Denoising Autoencoder",
        ),
        evaluate_across_splits(run_tabpfn_pipeline, X, y, groups, "TabPFN"),
    ]

    results_df = pd.DataFrame(stability_results).round(4)
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
    plot_metric_comparison(results_df)


if __name__ == "__main__":
    main()
