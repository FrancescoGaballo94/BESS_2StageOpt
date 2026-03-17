import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Make src/ importable when running as: python scripts/train_forecast.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.bess_opt.features import build_tensors   # data loading + windowing + scaling
from src.bess_opt.forecast import HybridLSTMModel # model architecture


def main():
    # ── CLI arguments ──────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Train BESS price forecast model")
    parser.add_argument("--data-dir",    default="data/raw",  help="Folder containing features_*.csv files")
    parser.add_argument("--models-dir",  default="models",    help="Folder to save weights and scaler")
    parser.add_argument("--epochs",      type=int,   default=50)
    parser.add_argument("--batch-size",  type=int,   default=32)
    parser.add_argument("--hidden-size", type=int,   default=64,  help="LSTM hidden state size")
    parser.add_argument("--train-split", type=float, default=0.8, help="Fraction of data used for training")
    parser.add_argument("--lr",          type=float, default=0.001)
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    scaler_path  = os.path.join(args.models_dir, "scaler_6F.pkl")   # normalization params — needed at inference
    weights_path = os.path.join(args.models_dir, "lstm_weights.pth") # best model weights

    # ── Data preparation ───────────────────────────────────────────────────
    print("Loading and windowing data...")
    # build_tensors loads all features_*.csv, applies 80/20 chronological split,
    # fits StandardScaler on train only (no leakage), saves scaler, returns sliding windows
    tr_xp, tr_xf, tr_y, va_xp, va_xf, va_y, scaler = build_tensors(
        args.data_dir, train_split=args.train_split, scaler_path=scaler_path
    )
    print(f"Train windows: {len(tr_xp):,}   Val windows: {len(va_xp):,}")
    print(f"Scaler saved → {scaler_path}")

    def to_loader(xp, xf, y, shuffle):
        # TensorDataset pairs the three arrays so DataLoader yields aligned batches
        # shuffle=True for training (breaks temporal order intentionally — each window is independent)
        # shuffle=False for validation (keeps temporal order for clean sequential evaluation)
        ds = TensorDataset(
            torch.tensor(xp, dtype=torch.float32),  # (N, 96, 6) past features
            torch.tensor(xf, dtype=torch.float32),  # (N, 96, 5) future exogenous drivers
            torch.tensor(y,  dtype=torch.float32),  # (N, 96)    target prices
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = to_loader(tr_xp, tr_xf, tr_y, shuffle=True)
    val_loader   = to_loader(va_xp, va_xf, va_y, shuffle=False)

    # ── Model setup ────────────────────────────────────────────────────────
    # Use GPU if available — falls back to CPU transparently
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model = HybridLSTMModel(
        input_size_past=6,    # DA_price + 5 exogenous features
        input_size_future=5,  # 5 exogenous features only (price excluded — unknown at bid time)
        hidden_size=args.hidden_size,
        num_layers=2,
        output_size=96,       # predict all 96 × 15-min steps of the next day at once
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()  # MSE in scaled space — penalises large errors more than MAE

    # Scaler col 0 = DA_price: used to convert normalised predictions back to real €/MWh for MAE reporting
    price_mean  = float(scaler.mean_[0])
    price_scale = float(scaler.scale_[0])

    # ── Training loop ──────────────────────────────────────────────────────
    best_val_loss = float("inf")  # tracks the best validation MSE seen so far

    for epoch in range(1, args.epochs + 1):

        # --- Train pass ---
        model.train()  # enables dropout
        train_loss = 0.0
        for xp, xf, y in train_loader:
            xp, xf, y = xp.to(device), xf.to(device), y.to(device)
            optimizer.zero_grad()          # clear gradients from previous batch
            loss = criterion(model(xp, xf), y)
            loss.backward()                # compute gradients via backpropagation
            optimizer.step()               # update weights
            train_loss += loss.item()

        # --- Validation pass ---
        model.eval()   # disables dropout for deterministic evaluation
        val_loss = val_mae = 0.0
        with torch.no_grad():  # no gradient tracking needed — saves memory and time
            for xp, xf, y in val_loader:
                xp, xf, y = xp.to(device), xf.to(device), y.to(device)
                pred = model(xp, xf)
                val_loss += criterion(pred, y).item()

                # Denormalise to €/MWh for interpretable MAE: x_real = x_scaled * std + mean
                pred_eur = pred.cpu().numpy() * price_scale + price_mean
                true_eur = y.cpu().numpy()    * price_scale + price_mean
                val_mae  += float(np.mean(np.abs(pred_eur - true_eur)))

        avg_train = train_loss / len(train_loader)
        avg_val   = val_loss   / len(val_loader)
        avg_mae   = val_mae    / len(val_loader)  # average MAE across all val batches

        # Save weights only when val loss improves — prevents saving an overfitting checkpoint
        marker = ""
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), weights_path)
            marker = "  ✓ saved"

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train MSE: {avg_train:.5f} | "
              f"Val MSE: {avg_val:.5f} | "
              f"Val MAE: {avg_mae:.2f} €/MWh{marker}")

    print(f"\nDone. Best val MSE: {best_val_loss:.5f}")
    print(f"Weights → {weights_path}")


if __name__ == "__main__":
    main()