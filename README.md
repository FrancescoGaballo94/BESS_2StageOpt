# BESS Optimization Project

A production-style simulation of a **Battery Energy Storage System (BESS)** participating in the German electricity market (DE-LU bidding zone). The project implements a realistic two-stage trading workflow — DA price forecast → day-ahead bid → intraday correction — and evaluates performance over a 2-year rolling backtest.

The asset modelled is a proxy for **Bollingstedt** (103.5 MW / 214 MWh), one of the largest BESS installations in Germany.

---

## What this project demonstrates

- **Realistic market workflow**: bids are placed using a price *forecast*, not actual prices — the optimizer never sees the future
- **Two-stage P&L decomposition**: DA profit (locked bids evaluated at actual clearing) vs ID correction profit (post-auction adjustment)
- **End-to-end ML pipeline**: feature fetch → scaler fit → LSTM training → inference → backtest → dashboard, all reproducible from scratch
- **No data leakage**: scaler fitted on training split only; NTC feature uses lag-1 proxy (yesterday's value) to avoid post-auction information

---

## Architecture

```text
┌─────────────────────────────────────────────────────┐
│  Day D-1 12:00  Pre-auction                         │
│                                                     │
│  ENTSO-E features  →  HybridLSTMModel               │
│  (RES forecast,       (96×15min price forecast)     │
│   load forecast,              │                     │
│   NTC lag proxy)              ▼                     │
│                        DA_optimization              │
│                        (Pyomo / GLPK LP)            │
│                        → ch_da, dis_da [locked]     │
└─────────────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────┐
│  Day D  00:00  Post-auction                         │
│                                                     │
│  Actual DA clearing prices known                    │
│                                                     │
│  da_profit = Σ (dis_da − ch_da) × actual_price      │
│                                                     │
│  ID_optimization (actual prices, starting from      │
│  locked DA position) → incremental id_profit        │
│                                                     │
│  total_profit = da_profit + id_profit               │
└─────────────────────────────────────────────────────┘

##Project structure
BESS_Project/
├── src/bess_opt/
│   ├── config.py          # BESS physical parameters
│   ├── optimizer.py       # Pyomo/GLPK LP — DA_optimization() + ID_optimization()
│   ├── features.py        # Feature loading, StandardScaler, sliding-window tensors
│   └── forecast.py        # HybridLSTMModel class + predict() inference function
│
├── scripts/
│   ├── fetch_features.py  # Bulk-fetch ENTSO-E data → data/raw/features_YYYY-MM-DD.csv
│   ├── train_forecast.py  # Train LSTM → lstm_weights.pth + scaler_6F.pkl
│   └── backtest.py        # Two-stage rolling backtest → backtest_results.csv
│
├── dashboard/
│   └── app.py             # 5-tab Dash app (see Dashboard section below)
│
├── configs/
│   └── secrets.yaml.example  # API key template
│
├── tests/
│   └── test_optimizer.py
│
├── models/                # .gitignored — regenerate via train_forecast.py
└── data/                  # .gitignored — regenerate via fetch_features.py


##Setup

# 1. Clone and create virtual environment
git clone https://github.com/YOUR_USERNAME/BESS_Project.git
cd BESS_Project
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set ENTSO-E API key (free registration at transparency.entsoe.eu)
$env:ENTSOE_API_KEY = "your-key-here"   # PowerShell
export ENTSOE_API_KEY="your-key-here"   # bash

# 4. Copy secrets template
cp configs/secrets.yaml.example configs/secrets.yaml

#Workflow

# Step 1 — Fetch ~805 days of ENTSO-E features (~20 min, 1.5s delay between calls)
python scripts/fetch_features.py --start=2024-01-01 --end=2026-03-15

# Step 2 — Train the LSTM price forecast model (~5 min on CPU, 50 epochs)
python scripts/train_forecast.py

# Step 3 — Run two-stage backtest (DA forecast → bid → ID correction)
python scripts/backtest.py --start=2024-01-02 --end=2026-03-15

# Step 4 — Launch the dashboard
python dashboard/app.py    # → http://localhost:8052



##Forecast model

Component	Detail
Encoder	2-layer LSTM, hidden=64, dropout=0.2
Decoder	Linear(544→128) → ReLU → Linear(128→96)
Past input	96×6 — yesterday's price + 5 exogenous features
Future input	96×5 — today's RES/load forecasts + NTC proxy (no price — unknown pre-auction)
Output	96 price predictions (24h at 15-min resolution)
Training split	80% chronological / 20% validation
Loss	MSE in scaled space


##Optimizer
The LP is implemented in Pyomo and solved with GLPK. Both DA and ID stages share the same _solve_optimization() engine:

DA: prev_charge = prev_discharge = 0 (blank slate)
ID: prev_charge = ch_da, prev_discharge = dis_da (starts from locked position, optimises the delta)
Constraints: SOC bounds (0 → capacity), power limits, charge/discharge mutual exclusion via variable bounds, cycle throughput limit.


##Test

pytest tests/