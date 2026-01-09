# bitcoin.py
# Bitcoin Market Regime Analysis & Price Direction Prediction (Self-contained script)
# - Reads 1-minute BTC/USD data
# - Aggregates to daily
# - Feature engineering: returns, volatility, RSI, SMA gap
# - Advanced EDA: skewness, kurtosis
# - KMeans regimes + regime stats + timeline + transitions
# - RSI zone analysis
# - Random Forest prediction + feature importance
# - Saves outputs (tables + figures) into ./outputs/

import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier


warnings.filterwarnings("ignore")


@dataclass
class Config:
    csv_path: str = "btcusd_1-min_data.csv"
    out_dir: str = "outputs"
    # Feature windows
    vol_window: int = 7
    rsi_window: int = 14
    sma_short: int = 7
    sma_long: int = 30
    # Clustering
    n_clusters: int = 3
    random_state: int = 42
    # Prediction
    rf_estimators: int = 400
    rf_max_depth: int | None = None


def ensure_outdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_and_prepare_minute_data(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.csv_path)

    # Try to find timestamp column robustly
    ts_candidates = [c for c in df.columns if c.lower() in {"timestamp", "time", "date", "datetime"}]
    if not ts_candidates:
        raise ValueError(
            "Could not find a timestamp column. Expected something like 'Timestamp' / 'Time' / 'Date'. "
            f"Columns found: {list(df.columns)}"
        )
    ts_col = ts_candidates[0]

    # DEBUG (now ts_col exists)
    print("Timestamp column detected:", ts_col)
    print("Raw Timestamp sample:", df[ts_col].head(3).tolist())
    print("Raw Timestamp dtype:", df[ts_col].dtype)

    # --- Timestamp parsing (your data is Unix epoch in SECONDS) ---
    if pd.api.types.is_numeric_dtype(df[ts_col]):
        df[ts_col] = pd.to_datetime(df[ts_col], unit="s", errors="coerce")
    else:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", infer_datetime_format=True)
    # -------------------------------------------------------------

    df = df.dropna(subset=[ts_col]).copy()
    print("Parsed year range:", df[ts_col].dt.year.min(), "-", df[ts_col].dt.year.max())

    # Sanity check: if still near 1970, parsing is wrong
    if df[ts_col].dt.year.min() <= 1971:
        raise ValueError(
            f"Timestamp parsing failed (min year={df[ts_col].dt.year.min()}). "
            "Your timestamp is likely epoch but not in seconds/ms as expected. "
            "Inspect the raw Timestamp column values."
        )

    df = df.set_index(ts_col).sort_index()

    # normalize OHLCV column names
    col_map = {}
    for col in df.columns:
        lc = col.lower()
        if lc == "open":
            col_map[col] = "Open"
        elif lc == "high":
            col_map[col] = "High"
        elif lc == "low":
            col_map[col] = "Low"
        elif lc == "close":
            col_map[col] = "Close"
        elif lc in {"volume", "vol"}:
            col_map[col] = "Volume"
    df = df.rename(columns=col_map)

    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns {missing}. Columns found: {list(df.columns)}")

    # Force numeric
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open","High","Low","Close","Volume"]).copy()

    # Remove non-positive prices (log return needs positive)
    df = df[(df["Close"] > 0) & (df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0)].copy()

    return df

def aggregate_to_daily(minute_df: pd.DataFrame) -> pd.DataFrame:
    daily = minute_df.resample("D").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    daily = daily.dropna().copy()
    return daily


def compute_features(daily: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = daily.copy()

    # Log returns
    d["returns"] = np.log(d["Close"] / d["Close"].shift(1))

    # Volatility (rolling std)
    d["volatility"] = d["returns"].rolling(cfg.vol_window).std()

    # RSI
    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(cfg.rsi_window).mean()
    avg_loss = loss.rolling(cfg.rsi_window).mean()
    rs = avg_gain / avg_loss
    d["rsi"] = 100 - (100 / (1 + rs))

    # SMA gap
    d["sma_short"] = d["Close"].rolling(cfg.sma_short).mean()
    d["sma_long"] = d["Close"].rolling(cfg.sma_long).mean()
    d["sma_gap"] = d["sma_short"] - d["sma_long"]

    # Target: next-day direction (1 if next day return > 0)
    d["target"] = (d["returns"].shift(-1) > 0).astype(int)

    d = d.dropna().copy()
    return d


def save_eda_outputs(d: pd.DataFrame, cfg: Config) -> None:
    # Return distribution stats
    ret_skew = float(skew(d["returns"]))
    ret_kurt = float(kurtosis(d["returns"]))  # excess kurtosis
    eda_stats = pd.DataFrame(
        {"metric": ["skewness(returns)", "kurtosis_excess(returns)"], "value": [ret_skew, ret_kurt]}
    )
    eda_stats.to_csv(os.path.join(cfg.out_dir, "eda_return_stats.csv"), index=False)

    # Volatility over time plot
    plt.figure(figsize=(12, 4))
    plt.plot(d.index, d["volatility"])
    plt.title("Volatility Over Time (Daily, Rolling)")
    plt.xlabel("Date")
    plt.ylabel("Volatility")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "volatility_over_time.png"), dpi=200)
    plt.close()

    # Returns histogram
    plt.figure(figsize=(7, 4))
    plt.hist(d["returns"], bins=80)
    plt.title("Distribution of Daily Log Returns")
    plt.xlabel("Log Return")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "returns_histogram.png"), dpi=200)
    plt.close()


def run_kmeans_regimes(d: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = d[["returns", "volatility", "rsi"]].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=cfg.n_clusters, random_state=cfg.random_state, n_init="auto")
    regimes = kmeans.fit_predict(X)
    d2 = d.copy()
    d2["regime"] = regimes

    # Regime statistics table
    regime_stats = d2.groupby("regime").agg(
        avg_return=("returns", "mean"),
        std_return=("returns", "std"),
        avg_volatility=("volatility", "mean"),
        avg_rsi=("rsi", "mean"),
        up_day_rate=("target", "mean"),
        count=("regime", "size"),
    ).reset_index()

    # Transition matrix (row-normalized)
    transition = pd.crosstab(
        d2["regime"],
        d2["regime"].shift(-1),
        normalize="index",
        rownames=["from_regime"],
        colnames=["to_regime"],
    )

    return d2, regime_stats, transition


def save_regime_outputs(d2: pd.DataFrame, regime_stats: pd.DataFrame, transition: pd.DataFrame, cfg: Config) -> None:
    regime_stats.to_csv(os.path.join(cfg.out_dir, "regime_statistics.csv"), index=False)
    transition.to_csv(os.path.join(cfg.out_dir, "regime_transition_matrix.csv"))

    # Scatter: returns vs volatility colored by regime
    plt.figure(figsize=(7, 5))
    plt.scatter(d2["volatility"], d2["returns"], c=d2["regime"], s=12)
    plt.title("Market Regimes (Returns vs Volatility)")
    plt.xlabel("Volatility")
    plt.ylabel("Returns")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "regimes_scatter_returns_volatility.png"), dpi=200)
    plt.close()

    # Regime timeline
    plt.figure(figsize=(12, 3))
    plt.scatter(d2.index, d2["regime"], c=d2["regime"], s=8)
    plt.yticks(sorted(d2["regime"].unique()))
    plt.title("Market Regimes Over Time")
    plt.xlabel("Date")
    plt.ylabel("Regime")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "regime_timeline.png"), dpi=200)
    plt.close()


def rsi_zone_analysis(d2: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = d2.copy()
    d["rsi_zone"] = pd.cut(
        d["rsi"],
        bins=[0, 30, 70, 100],
        labels=["Oversold (<30)", "Neutral (30-70)", "Overbought (>70)"],
        include_lowest=True,
    )
    rsi_effect = d.groupby("rsi_zone").agg(
        prob_up_next_day=("target", "mean"),
        count=("target", "size"),
        avg_return=("returns", "mean"),
        avg_volatility=("volatility", "mean"),
    ).reset_index()
    rsi_effect.to_csv(os.path.join(cfg.out_dir, "rsi_zone_effect.csv"), index=False)

    # Bar plot of probabilities
    plt.figure(figsize=(7, 4))
    plt.bar(rsi_effect["rsi_zone"].astype(str), rsi_effect["prob_up_next_day"])
    plt.title("Next-Day Up Probability by RSI Zone")
    plt.xlabel("RSI Zone")
    plt.ylabel("P(next-day up)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.out_dir, "rsi_zone_probability.png"), dpi=200)
    plt.close()

    return rsi_effect


def random_forest_prediction(d2: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """
    Time-aware evaluation with TimeSeriesSplit (no leakage).
    Features: returns, volatility, rsi, sma_gap, Volume
    """
    d = d2.copy()

    feature_cols = ["returns", "volatility", "rsi", "sma_gap", "Volume"]
    X = d[feature_cols].copy()
    y = d["target"].copy()

    # Fill any rare NaNs defensively
    X = X.replace([np.inf, -np.inf], np.nan).dropna()
    y = y.loc[X.index]

    tscv = TimeSeriesSplit(n_splits=5)
    accs, aucs = [], []

    last_fold_report = None
    last_fold_importance = None

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = RandomForestClassifier(
            n_estimators=cfg.rf_estimators,
            max_depth=cfg.rf_max_depth,
            random_state=cfg.random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        model.fit(X_train, y_train)

        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        acc = accuracy_score(y_test, pred)
        try:
            auc = roc_auc_score(y_test, prob)
        except Exception:
            auc = np.nan

        accs.append(acc)
        aucs.append(auc)

        # Keep last fold artifacts for reporting
        last_fold_report = classification_report(y_test, pred, output_dict=True)
        last_fold_importance = pd.DataFrame(
            {"feature": feature_cols, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)

    results = {
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_auc_mean": float(np.nanmean(aucs)),
        "cv_auc_std": float(np.nanstd(aucs)),
    }

    # Save results
    pd.DataFrame([results]).to_csv(os.path.join(cfg.out_dir, "rf_cv_results.csv"), index=False)

    if last_fold_importance is not None:
        last_fold_importance.to_csv(os.path.join(cfg.out_dir, "rf_feature_importance.csv"), index=False)

        # Plot feature importance
        plt.figure(figsize=(7, 4))
        plt.bar(last_fold_importance["feature"], last_fold_importance["importance"])
        plt.title("Random Forest Feature Importance (Last CV Fold)")
        plt.xlabel("Feature")
        plt.ylabel("Importance")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(cfg.out_dir, "rf_feature_importance.png"), dpi=200)
        plt.close()

    # Also save a readable classification report from last fold
    if last_fold_report is not None:
        rep_df = pd.DataFrame(last_fold_report).T
        rep_df.to_csv(os.path.join(cfg.out_dir, "rf_last_fold_classification_report.csv"))

    return last_fold_importance if last_fold_importance is not None else pd.DataFrame(), results


def main():
    cfg = Config()
    ensure_outdir(cfg.out_dir)

    minute_df = load_and_prepare_minute_data(cfg)
    daily = aggregate_to_daily(minute_df)
    d = compute_features(daily, cfg)

    # DEBUG PRINTS (geçici)
    print("minute_df:", minute_df.shape)
    print("daily:", daily.shape)
    print("d:", d.shape)
    print(daily[['Open', 'High', 'Low', 'Close', 'Volume']].head())

    # Save core dataset used in analysis
    d.to_csv(os.path.join(cfg.out_dir, "daily_features_dataset.csv"))

    # EDA outputs
    save_eda_outputs(d, cfg)

    # Regimes
    d2, regime_stats, transition = run_kmeans_regimes(d, cfg)
    d2.to_csv(os.path.join(cfg.out_dir, "daily_with_regimes.csv"))
    save_regime_outputs(d2, regime_stats, transition, cfg)

    # RSI zones
    _ = rsi_zone_analysis(d2, cfg)

    # Prediction (Random Forest)
    _, rf_summary = random_forest_prediction(d2, cfg)

    # Print a short console summary (optional)
    print("Done. Key outputs saved in ./outputs/")
    print("Random Forest CV Summary:", rf_summary)
    print("Files to use in slides:")
    print("- outputs/regimes_scatter_returns_volatility.png")
    print("- outputs/regime_timeline.png")
    print("- outputs/volatility_over_time.png")
    print("- outputs/returns_histogram.png")
    print("- outputs/rsi_zone_probability.png")
    print("- outputs/rf_feature_importance.png")
    print("Tables (CSV):")
    print("- outputs/regime_statistics.csv")
    print("- outputs/regime_transition_matrix.csv")
    print("- outputs/rsi_zone_effect.csv")
    print("- outputs/rf_cv_results.csv")


if __name__ == "__main__":
    main()
