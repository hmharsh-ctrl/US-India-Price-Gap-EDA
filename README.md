# US-India Overnight Gap Project: ADR spread for 9 US-listed India-linked equities
Dashboard :https://us-india-price-gap-eda-25r8kjd9au2wqlawytpvc2.streamlit.app/

This project studies how US-listed shares of India-linked companies drift from their Indian prices, and how that shows up
as price gaps. It covers **9 US-listed / cross-border India-linked equities** and a dataset of **50,000+ rows**.

| Universe | Question | Data |
|----------|----------|------|
| 9 US-listed India-linked equities | How far does the FX-adjusted US price sit from the NSE price, and on which days does the gap become unusual? | synthetic (default, 50,004 rows) or real via `fetch_real_data.py` |

## The 9 equities

| Company | US ticker | NSE twin | Shares per US share |
|---------|-----------|----------|---------------------|
| HDFC Bank | HDB | HDFCBANK.NS | 3 |
| ICICI Bank | IBN | ICICIBANK.NS | 2 |
| Infosys | INFY | INFY.NS | 1 |
| Wipro | WIT | WIPRO.NS | 1 |
| Dr. Reddy's | RDY | DRREDDY.NS | 1 |
| MakeMyTrip | MMYT | none | 1 |
| Sify Technologies | SIFY | none | 6 |
| Yatra Online | YTRA | none | 1 |
| Freshworks | FRSH | none | 1 |

MakeMyTrip, Sify, Yatra and Freshworks are US-listed but have no NSE listing. Their India-side price in the synthetic data is a
simulated India reference series, and `fetch_real_data.py` skips them. Edit `STOCKS` in `src/config.py` to change the list.

## Project layout

```
us-india-adr-gap/
├── app/
│   └── streamlit_dashboard.py     # the one dashboard: pick a data source in the sidebar
├── data/
│   ├── raw/                       # downloads (git-ignored)
│   └── processed/
│       └── us_india_stock_gap_ai.csv                 # synthetic dataset (9 stocks, 50,004 rows)
├── notebooks/
│   └── eda.ipynb                  # EDA
├── reports/figures/
├── src/
│   ├── config.py                  # tickers, paths, constants (edit here only)
│   ├── ai_briefing.py             # Gemini client, retry logic, offline briefing text
│   ├── generate_data.py           # synthetic generator
│   └── fetch_real_data.py         # real data via yfinance
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then add your GEMINI_API_KEY (optional)
```

## Run order (always from the project root)

```bash
python -m src.generate_data                           # synthetic dataset (offline), 9 stocks x 5,556 days = 50,004 rows
python -m src.fetch_real_data --start 2025-01-01 --end 2026-10-28    # optional real data (only the 5 stocks with an NSE twin)
jupyter notebook notebooks/eda.ipynb
py -m streamlit run app/streamlit_dashboard.py        # choose "Your CSV" or "Realistic simulation"
```

## Notes

- **The synthetic datasets are not real markets.** The US and NSE prices in `us_india_stock_gap_ai.csv` are independent random walks,
  so gaps are far larger than real ADR spreads (over 15 years they reach several hundred percent). The dashboard's
  "Realistic simulation" source uses mean-reverting spreads and stays within a few percent.
- Yahoo Finance data can have missing tickers, splits and bad ticks; check the output of `fetch_real_data.py`.
- The Gemini API key is read from `GEMINI_API_KEY` (env / `.env`).
