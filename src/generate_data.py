"""
Synthetic US-India ADR/NSE price-gap dataset generator (was main.py).

Builds random-walk ADR and NSE prices plus a USD/INR series, computes the
FX-adjusted ADR-implied price and the gap, and attaches a briefing to every
row whose |gap %| crosses the threshold (offline text, or live Gemini).

Usage (from the project root):
    python -m src.generate_data                       # offline, instant
    python -m src.generate_data --mode online         # live Gemini (needs GEMINI_API_KEY)
    python -m src.generate_data --mode online --max-online 50
"""

import argparse
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.ai_briefing import call_with_retry, get_client, offline_briefing
from src.config import (API_CALL_DELAY_SEC, DEFAULT_MODEL, DEFAULT_THRESHOLD,
                        HISTORY_DAYS, PROCESSED_FILE, RANDOM_SEED, STOCKS)


def generate_dataset(history_days=HISTORY_DAYS, threshold=DEFAULT_THRESHOLD,
                     mode="offline", model=DEFAULT_MODEL, max_online=25,
                     end_date=None, seed=RANDOM_SEED):
    """Return the full dataset as a DataFrame (does not write to disk)."""
    client = None
    if mode == "online":
        client, err = get_client()
        if err:
            print(f"Online mode unavailable ({err}). Falling back to offline briefings.")

    end_date = end_date or datetime.today()
    start_date = end_date - timedelta(days=history_days)
    date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(date_range)

    np.random.seed(seed)
    records = []
    online_calls = 0

    for key, meta in STOCKS.items():
        base_us = np.random.uniform(25, 120)
        base_nse = base_us * 85.0 / meta["ratio"]

        us_prices = base_us * np.cumprod(1 + np.random.normal(0.0003, 0.015, n))
        nse_prices = base_nse * np.cumprod(1 + np.random.normal(0.0003, 0.014, n))
        usdinr = 82.0 + np.cumsum(np.random.normal(0.001, 0.04, n))

        for i, d in enumerate(date_range):
            us_p, nse_p, fx = us_prices[i], nse_prices[i], usdinr[i]

            eq_price = (us_p * fx) / meta["ratio"]
            gap_inr = eq_price - nse_p
            gap_pct = (gap_inr / nse_p) * 100

            briefing, sentiment, source = "Normal market alignment.", 0.0, "n/a"

            if abs(gap_pct) >= threshold:
                sentiment = round(np.random.uniform(-7.0, 7.0), 1)
                briefing, source = offline_briefing(key, gap_pct), "offline"

                if client and online_calls < max_online:
                    prompt = (f"Provide a brief 1-sentence morning market briefing explaining "
                              f"why {key} experienced an overnight ADR-vs-NSE price gap of "
                              f"{gap_pct:+.2f}% on {d.strftime('%Y-%m-%d')}.")
                    text = call_with_retry(client, prompt, model)
                    online_calls += 1
                    time.sleep(API_CALL_DELAY_SEC)
                    if text:
                        briefing, source = f"Gemini ({model}): {text}", "online"

            records.append({
                "date": d.strftime("%Y-%m-%d"),
                "stock_name": key,
                "us_ticker": meta["us"],
                "nse_ticker": meta["nse"],
                "us_adr_price_usd": round(us_p, 2),
                "nse_close_inr": round(nse_p, 2),
                "usdinr": round(fx, 2),
                "adr_ratio": meta["ratio"],
                "indian_eq_price": round(eq_price, 2),
                "price_gap_inr": round(gap_inr, 2),
                "price_gap_pct": round(gap_pct, 2),
                "ai_sentiment_score": sentiment,
                "ai_briefing_source": source,
                "ai_morning_briefing": briefing,
            })

    return pd.DataFrame(records)


def save_dataset(df, path=PROCESSED_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["offline", "online"], default="offline")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--days", type=int, default=HISTORY_DAYS)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--max-online", type=int, default=25,
                   help="cap on live Gemini calls (remaining flagged rows use offline text)")
    args = p.parse_args()

    df = generate_dataset(args.days, args.threshold, args.mode, args.model, args.max_online)
    save_dataset(df)
    print(f"Done: {len(df):,} rows saved to {PROCESSED_FILE}")


if __name__ == "__main__":
    main()
