from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_5", "ret_10", "ret_20",
    "volatility_5", "volatility_20",
    "sma_5_gap", "sma_10_gap", "sma_20_gap", "sma_50_gap",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "volume_ratio", "high_low_range", "close_open_return",
]

def add_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy().sort_index()
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float).replace(0, np.nan)
    ret1 = close.pct_change()
    for n in [1, 2, 5, 10, 20]:
        df[f"ret_{n}"] = close.pct_change(n)
    df["volatility_5"] = ret1.rolling(5).std()
    df["volatility_20"] = ret1.rolling(20).std()
    for n in [5, 10, 20, 50]:
        df[f"sma_{n}_gap"] = close / close.rolling(n).mean() - 1.0
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["volume_ratio"] = volume / volume.rolling(20).mean()
    df["high_low_range"] = (df["High"] - df["Low"]) / close.replace(0, np.nan)
    df["close_open_return"] = close / df["Open"].replace(0, np.nan) - 1.0
    return df

def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    features = add_features(prices)
    # Future labels are generated only for training/evaluation, never included as features.
    for h in [2, 3, 5]:
        features[f"target_{h}"] = (features["Close"].shift(-h) > features["Close"]).astype(float)
        features.loc[features["Close"].shift(-h).isna(), f"target_{h}"] = np.nan
    return features.replace([np.inf, -np.inf], np.nan)

def make_latest_features(prices: pd.DataFrame) -> pd.DataFrame:
    f = add_features(prices).replace([np.inf, -np.inf], np.nan)
    return f.iloc[[-1]].copy()

def _new_model() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=7,
            l2_regularization=1.0,
            random_state=42,
        )),
    ])

def forecast_probabilities(dataset: pd.DataFrame, horizon: int):
    target = f"target_{horizon}"
    train = dataset.dropna(subset=[target]).copy()
    train = train.dropna(subset=FEATURE_COLUMNS, how="all")
    if len(train) < 100 or train[target].nunique() < 2:
        raise ValueError("Data latih tidak cukup atau label hanya memiliki satu kelas.")
    model = _new_model()
    model.fit(train[FEATURE_COLUMNS], train[target].astype(int))
    return model, len(train)

def walk_forward_backtest(prices: pd.DataFrame, horizon: int = 3, test_size: int = 180) -> pd.DataFrame:
    dataset = build_dataset(prices)
    target = f"target_{horizon}"
    dataset = dataset.dropna(subset=FEATURE_COLUMNS + [target]).copy()
    if len(dataset) < 160:
        return pd.DataFrame()
    n_test = min(test_size, max(20, len(dataset) // 3))
    start = len(dataset) - n_test
    predictions = []
    # Each test row is predicted by a model fit only on rows whose label endpoint
    # is strictly before the test timestamp, avoiding overlap/label leakage.
    for pos in range(start, len(dataset)):
        test_date = dataset.index[pos]
        train = dataset.iloc[:pos].copy()
        # Exclude rows where the future label uses a close at or after test_date.
        train = train.loc[(train.index.to_series().shift(-horizon) < test_date).fillna(False)]
        if len(train) < 100 or train[target].nunique() < 2:
            continue
        x_test = dataset.loc[[test_date], FEATURE_COLUMNS]
        model = _new_model()
        model.fit(train[FEATURE_COLUMNS], train[target].astype(int))
        p_up = float(model.predict_proba(x_test)[0, 1])
        actual = int(dataset.loc[test_date, target])
        current_close = float(prices.loc[test_date, "Close"])
        future_position = prices.index.get_loc(test_date) + horizon
        if future_position >= len(prices):
            continue
        future_close = float(prices["Close"].iloc[future_position])
        predictions.append({
            "date": test_date,
            "prob_up": p_up,
            "predicted_up": int(p_up >= 0.5),
            "actual_up": actual,
            "actual_return": future_close / current_close - 1.0,
        })
    if not predictions:
        return pd.DataFrame()
    return pd.DataFrame(predictions).set_index("date").sort_index()
