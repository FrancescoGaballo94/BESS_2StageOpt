import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from src.bess_opt.features import FEATURE_COLS, SEQ_LEN, PRED_LEN


class HybridLSTMModel(nn.Module):
    def __init__(self, input_size_past=6, input_size_future=5,
                 hidden_size=64, num_layers=2, output_size=96):
        super(HybridLSTMModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size_past,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        combined_size = hidden_size + (input_size_future * output_size)
        self.fc_combine = nn.Sequential(
            nn.Linear(combined_size, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, x_past, x_future):
        _, (h_n, _) = self.lstm(x_past)
        past_context   = h_n[-1]
        future_context = x_future.reshape(x_future.size(0), -1)
        return self.fc_combine(torch.cat((past_context, future_context), dim=1))


def predict(
    target_date: str,
    data_dir: str,
    model_path: str,
    scaler_path: str,
    device: str = "cpu",
) -> np.ndarray:
    """
    Forecast DA prices for target_date using pre-auction features.
    Uses yesterday's NTC as a lag proxy for today's (post-auction) NTC.
    Returns np.ndarray of shape (96,) in €/MWh.
    """
    yesterday = (pd.Timestamp(target_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    past_path   = os.path.join(data_dir, f"features_{yesterday}.csv")
    future_path = os.path.join(data_dir, f"features_{target_date}.csv")

    if not os.path.exists(past_path):
        raise FileNotFoundError(f"Past features not found: {past_path}")
    if not os.path.exists(future_path):
        raise FileNotFoundError(
            f"Future features not found: {future_path}\n"
            f"Run: python scripts/fetch_features.py --date={target_date}"
        )

    def load_day(path, date_str):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df = df[FEATURE_COLS]
        if len(df) < SEQ_LEN:
            raise ValueError(f"{path}: only {len(df)} rows (need {SEQ_LEN})")
        return df.iloc[:SEQ_LEN].values  # (96, 6)

    past_raw   = load_day(past_path,   yesterday)
    future_raw = load_day(future_path, target_date)

    # NTC lag proxy: yesterday's scheduled exchanges → today's estimate
    future_raw[:, 5] = past_raw[:, 5]

    scaler = joblib.load(scaler_path)
    past_scaled   = scaler.transform(past_raw)
    future_scaled = scaler.transform(future_raw)

    x_past   = past_scaled[np.newaxis, :, :]     # (1, 96, 6)
    x_future = future_scaled[np.newaxis, :, 1:]  # (1, 96, 5) — drop price col

    model = HybridLSTMModel(
        input_size_past=6, input_size_future=5,
        hidden_size=64, num_layers=2, output_size=96,
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        xp = torch.tensor(x_past,   dtype=torch.float32)
        xf = torch.tensor(x_future, dtype=torch.float32)
        pred_scaled = model(xp, xf).numpy()[0]  # (96,)

    price_mean  = float(scaler.mean_[0])
    price_scale = float(scaler.scale_[0])
    return pred_scaled * price_scale + price_mean