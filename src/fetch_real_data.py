"""
Real ADR vs NSE price-gap data from Yahoo Finance (was CSV.py).

Downloads ADR, NSE and USD/INR closes with yfinance, computes the FX-adjusted
gap, labels high-spread days, and optionally prints Gemini briefings for the
first few large gaps.

Usage (from the project root):
    python -m src.fetch_real_data
    python -m src.fetch_real_data --start 2025-01-01 --end 2026-09-12
"""

import argparse

import pandas as pd

from src.ai_briefing import call_with_retry, get_client
from src.config import (DEFAULT_MODEL, DEFAULT_THRESHOLD, FOREX_SYMBOL,
                        HIGH_SPREAD_PCT, REAL_DATA_FILE, STOCKS)


def extract_close_series(df, ticker_symbol):
    """Return a 1-D 'Close' Series regardless of yfinance's column layout."""
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.levels[0]:
            return df["Close"][ticker_symbol]
        elif ticker_symbol in df.columns.levels[0]:
            return df[ticker_symbol]["Close"]
    elif "Close" in df.columns:
        return df["Close"]
    return df.squeeze()


def fetch_and_process_adr_gaps(start_date, end_date):
    import yfinance as yf  # imported here so the rest of the project works without it

    print("Fetching USD/INR forex rates...")
    forex = extract_close_series(
        yf.download(FOREX_SYMBOL, start=start_date, end=end_date, progress=False), FOREX_SYMBOL)

    frames = []
    for key, info in STOCKS.items():
        if not info["nse"]:
            print(f"Skipping {info['name']} ({info['us']}): no NSE listing to compare against.")
            continue
        print(f"Processing {info['name']} ({info['us']})...")
        nse = extract_close_series(
            yf.download(info["nse"], start=start_date, end=end_date, progress=False), info["nse"])
        adr = extract_close_series(
            yf.download(info["us"], start=start_date, end=end_date, progress=False), info["us"])

        df = pd.DataFrame({"nse_close_inr": nse, "adr_close_usd": adr, "usd_inr": forex}).dropna()
        if df.empty:
            print(f"  No overlapping data for {key} ({info['us']} / {info['nse']}), skipping.")
            continue

        df["stock_name"] = key
        df["company_name"] = info["name"]
        df["adr_inr_equiv"] = (df["adr_close_usd"] * df["usd_inr"]) / info["ratio"]
        df["price_gap_inr"] = df["adr_inr_equiv"] - df["nse_close_inr"]
        df["price_gap_pct"] = df["price_gap_inr"] / df["nse_close_inr"] * 100
        df["regime"] = df["price_gap_pct"].apply(
            lambda x: "High Arbitrage Spread" if abs(x) >= HIGH_SPREAD_PCT else "Normal Alignment")
        frames.append(df.reset_index())

    if not frames:
        raise SystemExit("No data downloaded for any ticker (check network / tickers).")
    return pd.concat(frames, ignore_index=True)


def gap_briefing(client, model, company, date, adr_inr_equiv, nse_close_inr, gap_pct):
    prompt = f"""
You are a quantitative stock market sentiment analyst reviewing an overnight US ADR price gap event.

Data Point:
- Company: {company}
- Date: {date}
- US ADR Converted Price (INR): Rs {adr_inr_equiv:.2f}
- Previous Indian NSE Close (INR): Rs {nse_close_inr:.2f}
- Overnight Price Gap: {gap_pct:+.2f}%

Task:
Provide a concise 2-sentence morning market briefing explaining the sentiment behind this gap and what Indian investors should watch for at the 9:15 AM IST market open.
"""
    return call_with_retry(client, prompt, model) or "Briefing unavailable."


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--end", default="2026-09-12")
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args()

    df = fetch_and_process_adr_gaps(args.start, args.end)

    client, err = get_client()
    if client:
        print("\n--- SAMPLE GENERATIVE AI BRIEFINGS ---")
        for _, row in df[df["price_gap_pct"].abs() >= DEFAULT_THRESHOLD].head(3).iterrows():
            date = pd.to_datetime(row["Date"]).strftime("%Y-%m-%d")
            print(f"\n[{date}] {row['company_name']} ({row['price_gap_pct']:+.2f}%):")
            print(gap_briefing(client, args.model, row["company_name"], date,
                               row["adr_inr_equiv"], row["nse_close_inr"], row["price_gap_pct"]))
    else:
        print(f"\nSkipping AI briefings ({err})")

    REAL_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(REAL_DATA_FILE, index=False)
    print(f"\nSaved {len(df):,} rows to {REAL_DATA_FILE}")


if __name__ == "__main__":
    main()
