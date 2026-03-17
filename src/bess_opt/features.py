import os
import glob
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["DA_price", "Solar_Forecast", "Wind_On_Forecast",
                "Wind_Off_Forecast", "Load_Forecast", "NTC_FR_DE"]
SEQ_LEN  = 96   # 24h of past context (15-min steps)
PRED_LEN = 96   # 24h forecast horizon


def load_feature_dataset(data_dir: str) -> pd.DataFrame:
    """Concatenate all features_*.csv files into one sorted DataFrame."""
    paths = sorted(glob.glob(os.path.join(data_dir, "features_*.csv")))
    if not paths:
        raise FileNotFoundError(f"No features_*.csv files found in {data_dir}")

    frames = []
    for p in paths:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        # Drop the 4 rows belonging to the previous day (Berlin tz offset bleed)
        df = df[df.index.date == pd.Timestamp(os.path.basename(p)[9:19]).date()]
        frames.append(df)

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df[FEATURE_COLS].dropna()
    return df


def build_tensors(data_dir: str, train_split: float = 0.8, scaler_path: str | None = None):
    """
    Returns:
        train_X_past  (N_train, SEQ_LEN, 6)
        train_X_future(N_train, PRED_LEN, 5)
        train_Y       (N_train, PRED_LEN)
        val_X_past    (N_val,   SEQ_LEN, 6)
        val_X_future  (N_val,   PRED_LEN, 5)
        val_Y         (N_val,   PRED_LEN)
        scaler        fitted StandardScaler (also saved to scaler_path if given)
    """
    df = load_feature_dataset(data_dir)

    split_idx = int(len(df) * train_split)
    train_df  = df.iloc[:split_idx]
    val_df    = df.iloc[split_idx:]

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df)
    val_scaled   = scaler.transform(val_df)

    if scaler_path:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)

    def make_windows(arr):
        X_past, X_future, Y = [], [], []
        for i in range(len(arr) - SEQ_LEN - PRED_LEN + 1):
            t = i + SEQ_LEN
            X_past.append(arr[i:t, :])          # all 6 features
            X_future.append(arr[t:t+PRED_LEN, 1:])  # cols 1-5 (no price — not known yet)
            Y.append(arr[t:t+PRED_LEN, 0])      # col 0 = DA_price (target)
        return np.array(X_past), np.array(X_future), np.array(Y)

    tr_xp, tr_xf, tr_y = make_windows(train_scaled)
    va_xp, va_xf, va_y = make_windows(val_scaled)

    return tr_xp, tr_xf, tr_y, va_xp, va_xf, va_y, scaler