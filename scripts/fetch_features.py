import os
import argparse
import logging
import time
import pandas as pd
from datetime import date, timedelta
from entsoe import EntsoePandasClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

AREA      = "DE_LU"
NTC_FROM  = "FR"
COLUMNS   = ["DA_price", "Solar_Forecast", "Wind_On_Forecast",
             "Wind_Off_Forecast", "Load_Forecast", "NTC_FR_DE"]


def _to_utc_naive(s: pd.Series | pd.DataFrame):
    """Convert any tz-aware Series/DataFrame index to UTC, then strip tz."""
    if s.index.tz is not None:
        s = s.tz_convert("UTC")
    return s.tz_localize(None)


def fetch_one_day(client: EntsoePandasClient, date_str: str) -> pd.DataFrame | None:
    start = pd.Timestamp(date_str, tz="Europe/Berlin")
    end   = start + pd.Timedelta(days=1)

    try:
        # 1. DA prices — hourly Series → 15min
        prices = client.query_day_ahead_prices(AREA, start=start, end=end)
        prices = prices.resample("15min").ffill().iloc[:96]

        # 2. Wind + Solar forecast — 15min DataFrame (Solar, Wind On, Wind Off)
        res = client.query_wind_and_solar_forecast(AREA, start=start, end=end, psr_type=None)
        res = res.resample("15min").mean().interpolate().iloc[:96]

        # 3. Load forecast — hourly Series → 15min
        load = client.query_load_forecast(AREA, start=start, end=end)
        if isinstance(load, pd.DataFrame):
            load = load.iloc[:, 0]
        load = load.resample("15min").ffill().iloc[:96]
        
        # 4. NTC FR→DE scheduled exchanges — hourly Series → 15min
        ntc = client.query_scheduled_exchanges(NTC_FROM, AREA, start=start, end=end, dayahead=False)
        if isinstance(ntc, pd.DataFrame):
            ntc = ntc.iloc[:, 0]
        ntc = ntc.resample("15min").ffill().iloc[:96]

    except Exception as e:
        logger.error(f"{date_str}: ENTSO-E fetch failed — {e}")
        return None

    try:
        # Normalise all indices to UTC-naive for clean alignment
        prices = _to_utc_naive(prices)
        load   = _to_utc_naive(load)
        ntc    = _to_utc_naive(ntc)
        res    = _to_utc_naive(res)

        # prices is the reference — DA auction always returns exactly 24h
        ref_idx = prices.index  # 96 UTC-naive 15-min timestamps

        # Reindex all other series to match, forward-filling any gaps
        load = load.reindex(ref_idx, method="ffill")
        ntc  = ntc.reindex(ref_idx, method="ffill")
        res  = res.reindex(ref_idx, method="ffill")

        # RES: select by column name pattern, not position
        solar    = res[[c for c in res.columns if "Solar"   in str(c)]].squeeze()
        wind_on  = res[[c for c in res.columns if "Onshore" in str(c)]].squeeze()
        wind_off = res[[c for c in res.columns if "Offshore" in str(c)]].squeeze()
        if isinstance(wind_off, pd.DataFrame):
            wind_off = pd.Series(0.0, index=ref_idx)

        df = pd.DataFrame({
            "DA_price":          prices.values,
            "Solar_Forecast":    solar.values,
            "Wind_On_Forecast":  wind_on.values,
            "Wind_Off_Forecast": wind_off.values,
            "Load_Forecast":     load.values,
            "NTC_FR_DE":         ntc.values,
        }, index=ref_idx)

        if len(df) != 96:
            logger.warning(f"{date_str}: expected 96 rows, got {len(df)} — skipping")
            return None

        return df

    except Exception as e:
        logger.error(f"{date_str}: alignment failed — {e}")
        return None

def main():
    parser = argparse.ArgumentParser(
        description="Fetch ENTSO-E features (DA price + wind/solar/load/NTC) for BESS forecast model"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--date",  help="Single date YYYY-MM-DD")
    group.add_argument("--start", help="Start date YYYY-MM-DD (use with --end)")
    parser.add_argument("--end",        help="End date YYYY-MM-DD (inclusive, required with --start)")
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--force",  action="store_true", help="Re-fetch even if file exists")
    parser.add_argument("--delay",  type=float, default=1.5,
                        help="Seconds to wait between API calls (default 1.5)")
    args = parser.parse_args()

    if args.start and not args.end:
        parser.error("--start requires --end")

    api_key = os.environ.get("ENTSOE_API_KEY")
    if not api_key:
        raise ValueError("ENTSOE_API_KEY environment variable is not set")

    client = EntsoePandasClient(api_key=api_key)

    # Build date list
    if args.date:
        dates = [args.date]
    else:
        cur, end_d = date.fromisoformat(args.start), date.fromisoformat(args.end)
        dates = []
        while cur <= end_d:
            dates.append(cur.isoformat())
            cur += timedelta(days=1)

    logger.info(f"Fetching features for {len(dates)} day(s) → {args.output_dir}")
    ok = skipped = failed = 0

    for date_str in dates:
        out_path = os.path.join(args.output_dir, f"features_{date_str}.csv")

        if os.path.exists(out_path) and not args.force:
            logger.info(f"{date_str}: file exists, skipping (--force to re-fetch)")
            skipped += 1
            continue

        df = fetch_one_day(client, date_str)

        if df is not None:
            os.makedirs(args.output_dir, exist_ok=True)
            df.to_csv(out_path)
            logger.info(f"{date_str}: saved {len(df)} rows → {out_path}")
            ok += 1
        else:
            failed += 1

        if len(dates) > 1:
            time.sleep(args.delay)

    print(f"\nDone  ok={ok}  skipped={skipped}  failed={failed}")
    if failed:
        print(f"Re-run with --force --start=... --end=... to retry failed days")


if __name__ == "__main__":
    main()