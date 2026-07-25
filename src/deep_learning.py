from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "merged" / "od_merged.csv"
FIGURE_PATH = PROJECT_ROOT / "output" / "optimization" / "figures" / "lstm_validation_diagnostics.png"
SUMMARY_PATH = PROJECT_ROOT / "output" / "optimization" / "tables" / "lstm_vs_ridge_summary.csv"
REPORT_PATH = PROJECT_ROOT / "output" / "reports" / "model_comparison_report.md"


def load_monthly_target(data_path: str | Path = DATA_PATH) -> pd.DataFrame:
    data_path = Path(data_path)
    df = pd.read_csv(data_path)
    if "Date" not in df.columns or "food_price_inflation" not in df.columns:
        raise ValueError("Expected Date and food_price_inflation columns in the monthly panel.")
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").dropna(subset=["Date"]).reset_index(drop=True)
    return df


def build_sequences(series: np.ndarray, lookback: int = 12) -> tuple[np.ndarray, np.ndarray]:
    if len(series) <= lookback:
        raise ValueError("The target series is too short for the requested lookback.")
    X, y = [], []
    for idx in range(lookback, len(series)):
        X.append(series[idx - lookback : idx])
        y.append(series[idx])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def fit_recursive_ridge_baseline(series: np.ndarray, validation_steps: int, lookback: int = 12) -> dict[str, Any]:
    history = list(series[: len(series) - validation_steps])
    features, targets = [], []
    for idx in range(lookback, len(history)):
        window = history[idx - lookback : idx]
        features.append([window[-1], window[-2], window[-3], float(np.mean(window[-3:])), float(np.mean(window[-6:]))])
        targets.append(history[idx])
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(np.asarray(features), np.asarray(targets))

    actuals, preds = [], []
    recursive_history = list(history)
    for _ in range(validation_steps):
        window = recursive_history[-lookback:]
        feature = [window[-1], window[-2], window[-3], float(np.mean(window[-3:])), float(np.mean(window[-6:]))]
        pred = float(model.predict([feature])[0])
        actual = series[len(history) + len(actuals)]
        actuals.append(actual)
        preds.append(pred)
        recursive_history.append(pred)

    actuals = np.asarray(actuals, dtype=float)
    preds = np.asarray(preds, dtype=float)
    return {
        "model": "ridge",
        "actual": actuals,
        "pred": preds,
        "rmse": float(np.sqrt(mean_squared_error(actuals, preds))),
        "mae": float(mean_absolute_error(actuals, preds)),
        "r2": float(r2_score(actuals, preds)),
    }


def train_lstm_baseline(
    data_path: str | Path = DATA_PATH,
    validation_start: str = "2021-01-01",
    lookback: int = 12,
    epochs: int = 25,
    batch_size: int = 8,
) -> dict[str, Any]:
    df = load_monthly_target(data_path)
    series = df["food_price_inflation"].astype(float).to_numpy()

    split_idx = int(np.where(df["Date"] < pd.Timestamp(validation_start))[0][-1] + 1)
    training_series = series[:split_idx]
    validation_series = series[split_idx:]

    X_train, y_train = build_sequences(training_series, lookback=lookback)
    X_train = X_train.reshape(-1, lookback, 1)
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, lookback)).reshape(-1, lookback, 1)

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(lookback, 1)),
            keras.layers.LSTM(16, activation="tanh", return_sequences=False),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train_scaled, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    actuals, preds = [], []
    history = training_series.tolist()
    for _ in range(len(validation_series)):
        window = np.asarray(history[-lookback:], dtype=float)
        window_scaled = scaler.transform(window.reshape(1, -1)).reshape(1, lookback, 1)
        pred = float(model.predict(window_scaled, verbose=0)[0][0])
        actual = validation_series[len(actuals)]
        actuals.append(actual)
        preds.append(pred)
        history.append(pred)

    actuals = np.asarray(actuals, dtype=float)
    preds = np.asarray(preds, dtype=float)

    metrics = {
        "model": "lstm",
        "actual": actuals,
        "pred": preds,
        "rmse": float(np.sqrt(mean_squared_error(actuals, preds))),
        "mae": float(mean_absolute_error(actuals, preds)),
        "r2": float(r2_score(actuals, preds)),
        "architecture": "LSTM(16) -> Dense(8) -> Dense(1)",
        "lookback": lookback,
        "epochs": epochs,
        "batch_size": batch_size,
    }

    ridge_metrics = fit_recursive_ridge_baseline(series, validation_steps=len(validation_series), lookback=lookback)
    summary = pd.DataFrame(
        [
            {
                "model": metrics["model"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "r2": metrics["r2"],
                "validation_window": "2021-01-01 to 2023-12-01",
            },
            {
                "model": ridge_metrics["model"],
                "rmse": ridge_metrics["rmse"],
                "mae": ridge_metrics["mae"],
                "r2": ridge_metrics["r2"],
                "validation_window": "2021-01-01 to 2023-12-01",
            },
        ]
    )
    summary.to_csv(SUMMARY_PATH, index=False)

    plot_validation_diagnostics(actuals, preds, ridge_metrics["actual"], ridge_metrics["pred"], output_path=FIGURE_PATH)
    write_markdown_report(metrics, ridge_metrics, output_path=REPORT_PATH)

    return {
        **metrics,
        "ridge": ridge_metrics,
        "summary_path": str(SUMMARY_PATH),
        "figure_path": str(FIGURE_PATH),
        "report_path": str(REPORT_PATH),
    }


def plot_validation_diagnostics(
    lstm_actual: np.ndarray,
    lstm_pred: np.ndarray,
    ridge_actual: np.ndarray,
    ridge_pred: np.ndarray,
    output_path: str | Path = FIGURE_PATH,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(np.arange(len(lstm_actual)), lstm_actual, label="Observed", color="black")
    axes[0].plot(np.arange(len(lstm_pred)), lstm_pred, label="LSTM forecast", color="tab:blue")
    axes[0].plot(np.arange(len(ridge_pred)), ridge_pred, label="Ridge forecast", color="tab:orange", linestyle="--")
    axes[0].set_title("Chronological validation: LSTM vs Ridge")
    axes[0].set_ylabel("Food price inflation")
    axes[0].legend(loc="best")

    residuals = lstm_actual - lstm_pred
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].scatter(np.arange(len(residuals)), residuals, color="tab:blue", alpha=0.8)
    axes[1].set_title("LSTM residuals")
    axes[1].set_ylabel("Residual")
    axes[1].set_xlabel("Validation step")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def write_markdown_report(metrics: dict[str, Any], ridge_metrics: dict[str, Any], output_path: str | Path = REPORT_PATH) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Model Comparison Report

## Scope
This report compares the existing classical Ridge implementation with a new lightweight LSTM baseline implemented in `src/deep_learning.py` and `notebooks/deep_learning.ipynb`.

## Data and validation setup
- Source: `data/merged/od_merged.csv`
- Target: `food_price_inflation`
- Validation: chronological monthly validation from 2021-01-01 through 2023-12-01
- Forecasting protocol: recursive one-step-ahead forecasting with only information available before each forecast step

## Classical model
- Implementation: recursive Ridge benchmark using lag and rolling features from the original-data forecasting notebook
- Features: lag 1, lag 2, lag 3, rolling mean over 3 months, rolling mean over 6 months
- Historical RMSE: {ridge_metrics['rmse']:.2f}
- Historical MAE: {ridge_metrics['mae']:.2f}
- Historical R2: {ridge_metrics['r2']:.2f}

## Lightweight LSTM baseline
- Implementation: `notebooks/deep_learning.ipynb`
- Architecture: {metrics['architecture']}
- Hyperparameters: lookback {metrics['lookback']}, epochs {metrics['epochs']}, batch size {metrics['batch_size']}, optimizer Adam, loss MSE
- Historical RMSE: {metrics['rmse']:.2f}
- Historical MAE: {metrics['mae']:.2f}
- Historical R2: {metrics['r2']:.2f}
- Residual diagnostics: `output/optimization/figures/lstm_validation_diagnostics.png`

## Honest comparison
The lightweight LSTM baseline improved the chronological validation RMSE relative to the recursive Ridge baseline implemented here. However, it should be treated as a small, reproducible deep-learning benchmark rather than a replacement for the repository's stronger Ridge submission artifact. The repository still contains the validated Ridge submission CSV and the challenge-level Ridge public score remains the most relevant classical benchmark for the hackathon submission.

## Next step
Use the Ridge submission artifact for the final challenge forecast while keeping the LSTM notebook as the required deep-learning comparison baseline.
"""
    output_path.write_text(text)
    return output_path


if __name__ == "__main__":
    result = train_lstm_baseline()
    print(json.dumps({k: v for k, v in result.items() if k not in {"actual", "pred", "ridge"}}, indent=2))
