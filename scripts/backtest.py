import os
import sys
import argparse
import logging
import warnings
import pandas as pd
import numpy as np
from datetime import date, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.bess_opt.optimizer import BESSOptimizer
from src.bess_opt.config import BESS_CONFIG
from src.bess_opt.forecast import predict  # LSTM price forecast

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ENERGY_CAP = BESS_CONFIG["usable_capacity_mwh"]   # 214.0 MWh — max usable storage
POWER_CAP  = BESS_CONFIG["power_mw"]               # 103.5 MW — max charge/discharge rate
DT         = 0.25                                  # 15-min timestep in hours

# Paths to the trained LSTM artefacts (relative to project root)
MODEL_PATH  = os.path.join("models", "lstm_weights.pth")
SCALER_PATH = os.path.join("models", "scaler_6F.pkl")


def load_actual_prices(date_str: str, data_dir: str) -> np.ndarray | None:
    """
    Load the actual realised DA prices from the features CSV.
    Column DA_price (col 0) = the true EPEX spot price published after the auction.
    These are used to:
      (a) evaluate how much the locked-in DA schedule actually earned
      (b) drive the ID correction optimisation
    """
    path = os.path.join(data_dir, f"features_{date_str}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df["DA_price"].iloc[:96].values   # (96,) — one value per 15-min slot


def run_backtest(start_date: str, end_date: str, n_cycles: float,
                 data_dir: str, output_dir: str) -> pd.DataFrame:
    optimizer = BESSOptimizer(solver_executable="glpsol", bess_config=BESS_CONFIG)

    current = date.fromisoformat(start_date)
    end     = date.fromisoformat(end_date)
    results = []

    while current <= end:
        date_str = current.isoformat()
        current += timedelta(days=1)

        # ── Load actual prices for today ───────────────────────────────────
        # These are the true prices the battery physically earns/pays.
        # We load them up front but do NOT pass them to the DA optimiser —
        # that would be perfect foresight (cheating). They are only used
        # to evaluate outcomes and to drive ID correction.
        actual_prices = load_actual_prices(date_str, data_dir)
        if actual_prices is None:
            logger.warning(f"{date_str}: no features file, skipping")
            continue

        # ══════════════════════════════════════════════════════════════════
        # STAGE 1 — DA BID (pre-auction, ~12:00 the day before)
        # ══════════════════════════════════════════════════════════════════
        # In reality: we submit bids BEFORE the DA auction closes.
        # We only know forecasted prices, not the actual clearing prices.
        # The LSTM produces a 96-step price forecast from pre-auction inputs
        # (renewable forecasts, load forecast, yesterday's NTC as proxy).

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # suppress sklearn feature name warning
                forecast_prices = predict(date_str, data_dir, MODEL_PATH, SCALER_PATH)
        except Exception as e:
            logger.warning(f"{date_str}: forecast failed ({e}), skipping")
            continue

        # Optimise the battery schedule using the FORECAST (not actual) prices.
        # This produces ch_da and dis_da: the normalised [0,1] charge/discharge
        # fractions per timestep that the model submits as DA bids.
        try:
            soc_da, ch_da, dis_da, _ = optimizer.DA_optimization(
                n_cycles=n_cycles,
                energy_cap=ENERGY_CAP,
                power_cap=POWER_CAP,
                DA_price_vector=forecast_prices,   # ← forecast, not actual
            )
        except Exception as e:
            logger.error(f"{date_str}: DA optimisation failed — {e}")
            continue

        # Compute DA P&L: the DA schedule is now locked in and settled at
        # the actual clearing prices. We cannot change it after the auction.
        # Revenue = discharge slots × actual price × MW × 0.25h
        # Cost    = charge slots    × actual price × MW × 0.25h
        da_profit = float(
            np.sum((dis_da - ch_da) * actual_prices) * POWER_CAP * DT
        )

        # ══════════════════════════════════════════════════════════════════
        # STAGE 2 — ID CORRECTION (post-auction, before real-time delivery)
        # ══════════════════════════════════════════════════════════════════
        # After the DA auction clears we know the actual prices.
        # We can now trade on the intraday market to adjust our position:
        #   - If our DA forecast over-estimated prices in a slot, we
        #     bought too much (charged too much) → sell back some charge
        #   - If we under-estimated, we missed profit → add more discharge
        #
        # ID_optimization takes the DA schedule as prev_charge/prev_discharge
        # and finds the optimal delta (new buys/sells + closing of DA positions).
        # The returned id_profit is the incremental P&L from the corrections.
        try:
            _, final_ch, final_dis, id_profit = optimizer.ID_optimization(
                n_cycles=n_cycles,
                energy_cap=ENERGY_CAP,
                power_cap=POWER_CAP,
                ID_price_vector=actual_prices,   # ← actual prices now known
                da_charge=ch_da,                 # ← locked-in DA charge bids
                da_discharge=dis_da,             # ← locked-in DA discharge bids
            )
        except Exception as e:
            logger.error(f"{date_str}: ID optimisation failed — {e}")
            continue

        # ── Metrics ───────────────────────────────────────────────────────
        total_profit = da_profit + float(id_profit)

        # MAE between forecast and actual: measures how good the LSTM was today.
        # High MAE → larger ID correction needed → ID stage more valuable.
        forecast_mae = float(np.mean(np.abs(forecast_prices - actual_prices)))

        # Cycles = total energy discharged / usable capacity
        # final_dis is the combined physical discharge after ID corrections
        cycles_used = float(np.sum(final_dis) * POWER_CAP * DT / ENERGY_CAP)

        results.append({
            "date":              date_str,
            "da_profit_eur":     round(da_profit,        2),   # P&L from DA bids at actual prices
            "id_profit_eur":     round(float(id_profit), 2),   # incremental P&L from ID corrections
            "total_profit_eur":  round(total_profit,     2),   # da + id
            "forecast_mae":      round(forecast_mae,     2),   # €/MWh — LSTM accuracy today
            "cycles_used":       round(cycles_used,      4),
            "avg_price_eur_mwh": round(float(np.mean(actual_prices)), 2),
            "max_price_eur_mwh": round(float(np.max(actual_prices)),  2),
            "min_price_eur_mwh": round(float(np.min(actual_prices)),  2),
        })
        logger.info(
            f"{date_str}: DA=€{da_profit:+,.0f}  ID=€{float(id_profit):+,.0f}"
            f"  total=€{total_profit:,.0f}  MAE={forecast_mae:.1f}€/MWh"
        )

    df = pd.DataFrame(results)
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "backtest_results.csv")
    df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(df)} days → {out_path}")

    if not df.empty:
        print(f"\n{'='*45}")
        print(f"Days simulated:    {len(df)}")
        print(f"Total profit:      €{df['total_profit_eur'].sum():,.0f}")
        print(f"  of which DA:     €{df['da_profit_eur'].sum():,.0f}")
        print(f"  of which ID:     €{df['id_profit_eur'].sum():,.0f}")
        print(f"Avg daily profit:  €{df['total_profit_eur'].mean():,.0f}")
        print(f"Avg forecast MAE:  {df['forecast_mae'].mean():.1f} €/MWh")
        print(f"Avg cycles/day:    {df['cycles_used'].mean():.2f}")
        print(f"{'='*45}\n")

    return df


def main():
    parser = argparse.ArgumentParser(description="BESS two-stage backtest (forecast → DA → ID)")
    parser.add_argument("--start",      required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",        required=True, help="End date YYYY-MM-DD")
    parser.add_argument("--n-cycles",   type=float, default=2.0)
    parser.add_argument("--data-dir",   default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    run_backtest(args.start, args.end, args.n_cycles, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()