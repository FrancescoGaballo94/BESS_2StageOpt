import os
import argparse
import logging
import pandas as pd
from entsoe import EntsoePandasClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

AREA = "DE_LU"  # Germany-Luxembourg bidding zone (Bollingstedt)

def fetch_da_prices(api_key: str, date: str) -> pd.Series:
    client = EntsoePandasClient(api_key=api_key)
    start = pd.Timestamp(date, tz="Europe/Berlin")
    end = start + pd.Timedelta(days=1)
    prices = client.query_day_ahead_prices(AREA, start=start, end=end)
    return prices

def resample_to_15min(prices: pd.Series) -> pd.Series:
    """ENTSO-E DE prices are hourly — resample to 15min for the optimizer"""
    if len(prices) < 96:
        prices = prices.resample("15min").ffill()
        logger.info(f"Resampled to 15-min: {len(prices)} points")
    prices=prices[:96]
    return prices

def save_prices(prices: pd.Series, date: str, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"da_prices_{date}.csv")
    prices.to_csv(path, header=["price_eur_mwh"])
    logger.info(f"Saved to {path}")
    return path

def main():
    parser = argparse.ArgumentParser(description="Fetch DA prices from ENTSO-E")
    parser.add_argument("--date", required=True, help="Date YYYY-MM-DD")
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()

    api_key = os.environ.get("ENTSOE_API_KEY")
    if not api_key:
        raise ValueError("ENTSOE_API_KEY environment variable is not set")

    logger.info(f"Fetching DA prices for {args.date} ({AREA})...")
    prices = fetch_da_prices(api_key, args.date)
    prices = resample_to_15min(prices)

    assert len(prices) == 96, f"Expected 96 price points, got {len(prices)}"

    path = save_prices(prices, args.date, args.output_dir)
    print(prices.describe())

if __name__ == "__main__":
    main()