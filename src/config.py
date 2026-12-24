"""
Single source of truth for paths, tickers and constants.

Every script (data generation, real-data fetch, dashboard, notebook) imports
from here, so a ticker, ADR ratio or file path only ever needs changing once.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Optional: load GEMINI_API_KEY etc. from a local .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

# ------------------------------- Paths -------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

PROCESSED_FILE = PROCESSED_DIR / "us_india_stock_gap_ai.csv"  # used by dashboard + notebook
REAL_DATA_FILE = RAW_DIR / "real_adr_gaps.csv"                # output of fetch_real_data.py

# ------------------------------- Stocks ------------------------------------
# The 9 US-listed / cross-border India-linked equities used in this project.
# ratio = number of Indian equity shares represented by 1 US-listed share/ADS.
# nse   = NSE twin used for the ADR-vs-NSE gap. MakeMyTrip, Sify and Yatra have no NSE listing (None),
#         so their India-side price is a simulated India reference series, and real downloads skip them.
STOCKS = {
    "HDFC_BANK":  {"name": "HDFC Bank",        "us": "HDB",  "nse": "HDFCBANK.NS",  "ratio": 3},
    "ICICI_BANK": {"name": "ICICI Bank",       "us": "IBN",  "nse": "ICICIBANK.NS", "ratio": 2},
    "INFOSYS":    {"name": "Infosys",          "us": "INFY", "nse": "INFY.NS",      "ratio": 1},
    "WIPRO":      {"name": "Wipro",            "us": "WIT",  "nse": "WIPRO.NS",     "ratio": 1},
    "DR_REDDYS":  {"name": "Dr. Reddy's",      "us": "RDY",  "nse": "DRREDDY.NS",   "ratio": 1},
    "MAKEMYTRIP": {"name": "MakeMyTrip",       "us": "MMYT", "nse": None,           "ratio": 1},
    "SIFY":       {"name": "Sify Technologies", "us": "SIFY", "nse": None,          "ratio": 6},
    "YATRA":      {"name": "Yatra Online",     "us": "YTRA", "nse": None,           "ratio": 1},
    "FRESHWORKS": {"name": "Freshworks",       "us": "FRSH", "nse": None,           "ratio": 1},
}

FOREX_SYMBOL = "INR=X"

# ------------------------------- Analysis ----------------------------------
HISTORY_DAYS = 5555          # length of the synthetic history (9 stocks x 5,556 days = 50,004 rows)
DEFAULT_THRESHOLD = 1.5      # |gap %| at which an event is flagged
HIGH_SPREAD_PCT = 2.0        # |gap %| labelled "High Arbitrage Spread" (real-data script)
RANDOM_SEED = 42

# ------------------------------- Gemini ------------------------------------
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
API_CALL_DELAY_SEC = 1.0
MAX_CONSECUTIVE_FAILURES = 5
