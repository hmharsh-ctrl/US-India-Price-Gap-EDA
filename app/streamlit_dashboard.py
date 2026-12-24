"""ADR Spread Monitor (Streamlit).

Data sources (sidebar):
  - Your CSV / Realistic simulation: ADR view of the 9 US-listed India-linked equities

Run: py -m streamlit run app/streamlit_dashboard.py
"""

import json
import os
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ================================ CONFIG ====================================

STOCKS = {
    "HDFC_BANK":  {"label": "HDFC Bank",         "us": "HDB",  "nse": "HDFCBANK.NS",  "ratio": 3},
    "ICICI_BANK": {"label": "ICICI Bank",        "us": "IBN",  "nse": "ICICIBANK.NS", "ratio": 2},
    "INFOSYS":    {"label": "Infosys",           "us": "INFY", "nse": "INFY.NS",      "ratio": 1},
    "WIPRO":      {"label": "Wipro",             "us": "WIT",  "nse": "WIPRO.NS",     "ratio": 1},
    "DR_REDDYS":  {"label": "Dr. Reddy's",       "us": "RDY",  "nse": "DRREDDY.NS",   "ratio": 1},
    "MAKEMYTRIP": {"label": "MakeMyTrip",        "us": "MMYT", "nse": None,           "ratio": 1},
    "SIFY":       {"label": "Sify Technologies", "us": "SIFY", "nse": None,           "ratio": 6},
    "YATRA":      {"label": "Yatra Online",      "us": "YTRA", "nse": None,           "ratio": 1},
    "FRESHWORKS": {"label": "Freshworks",        "us": "FRSH", "nse": None,           "ratio": 1},
}
HERE = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(HERE, "us_india_stock_gap_ai.csv")   # the file from your EDA folder
SIM_FILE = os.path.join(HERE, "adr_spread_data_v3.csv")      # realistic simulation (auto-created)
HISTORY_DAYS = 7780   # business days in this window x 9 stocks = 50,000+ rows

MODEL_NAME = "gemini-3.6-flash"      # the only model this app uses
API_CALL_DELAY_SEC = 1.0
MAX_CONSECUTIVE_FAILURES = 4

REQUIRED = {"date", "stock_name", "us_adr_price_usd", "nse_close_inr", "usdinr",
            "adr_ratio", "indian_eq_price", "price_gap_inr", "price_gap_pct"}

# per data source: label, default flag level, slider max, slider step
SOURCES = {
    "csv": {"name": "Your CSV (EDA folder)", "thr": 50.0, "max": 150.0, "step": 1.0},
    "sim": {"name": "Realistic simulation", "thr": 1.5, "max": 5.0, "step": 0.1},
}

INK, SLATE, RULE = "#0F172A", "#5B6B87", "#D8E2F0"          # cool light "aqua" theme
ACCENT, GREEN, RED, AMBER = "#0891B2", "#059669", "#E11D48", "#D97706"
PANEL = "#FFFFFF"

try:
    st.set_page_config(page_title="ADR Spread Monitor", page_icon=":material/monitoring:", layout="wide")
except Exception:
    st.set_page_config(page_title="ADR Spread Monitor", layout="wide")

# ============================ ANIMATED BACKDROP =============================
# Two slow price lines (NYSE and NSE) with the spread shaded between them.

def spread_wave_uri(width: int = 1200) -> str:
    """SVG tile as a data URI. Whole-number wave cycles make it repeat without a seam."""
    t = np.linspace(0, 2 * np.pi, 121)
    x = t / (2 * np.pi) * width
    nse = 180 + 34 * np.sin(2 * t) + 12 * np.sin(5 * t + 1.3)
    nyse = nse - 26 - 22 * np.sin(3 * t + 0.6)

    def pts(ys, xs=x):
        return " ".join(f"{a:.0f},{b:.1f}" for a, b in zip(xs, ys))

    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='320' fill='none'>"
           f"<polygon points='{pts(nyse)} {pts(nse[::-1], x[::-1])}' fill='#22D3EE' fill-opacity='.10'/>"
           f"<polyline points='{pts(nyse)}' stroke='#0891B2' stroke-opacity='.32' stroke-width='2'/>"
           f"<polyline points='{pts(nse)}' stroke='#7C3AED' stroke-opacity='.24' stroke-width='2'/></svg>")
    return "data:image/svg+xml," + quote(svg)


# ================================== THEME ===================================
# The design is light. A dark browser/system or config.toml theme would turn inputs, alerts and chart
# text dark-on-dark, so switch Streamlit itself to light and rerun once to apply it.
LIGHT_THEME = {"theme.base": "light", "theme.backgroundColor": "#F4F8FD",
               "theme.secondaryBackgroundColor": "#FFFFFF", "theme.textColor": INK}
if any(st.get_option(k) != v for k, v in LIGHT_THEME.items()):
    for k, v in LIGHT_THEME.items():
        st._config.set_option(k, v)
    st.rerun()

# ================================== STYLE ===================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Manrope:wght@400;500;600;700&display=swap');
:root{--bg:#F4F8FD;--panel:rgba(255,255,255,.86);--line:#D8E2F0;--ink:#0F172A;--slate:#5B6B87;--accent:#0891B2;--accent2:#2563EB;--accent3:#7C3AED;--green:#059669;--red:#E11D48;--amber:#D97706;}
html, body, [class*="css"], .stApp { font-family:'Manrope', sans-serif; color:var(--ink); }
.stApp { background:var(--bg) !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], .main, [data-testid="stBottom"] > div { background:transparent !important; }
[data-testid="stAppViewContainer"] { z-index:1; }
[data-testid="stHeader"] { background:transparent !important; }
.stApp [data-testid="stMarkdownContainer"] p, .stApp label, [data-testid="stWidgetLabel"] p { color:var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:var(--slate) !important; }
h1, h2, h3 { font-family:'Sora', sans-serif !important; color:var(--ink) !important; letter-spacing:-0.01em; }
h3 { margin-bottom:.2rem; }
#MainMenu, footer { visibility:hidden; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top:2.2rem; padding-left:2rem; padding-right:2rem; max-width:100% !important; width:100% !important; }

/* ---------- animated aurora + moving grid backdrop ---------- */
.stApp::before { content:""; position:fixed; inset:-20%; z-index:0; pointer-events:none; filter:blur(30px);
  background:radial-gradient(40% 35% at 20% 25%, rgba(34,211,238,.17), transparent 70%),
             radial-gradient(35% 30% at 80% 15%, rgba(99,102,241,.20), transparent 70%),
             radial-gradient(40% 40% at 70% 85%, rgba(45,212,191,.13), transparent 70%),
             radial-gradient(30% 30% at 10% 90%, rgba(167,139,250,.12), transparent 70%);
  animation:aurora 22s ease-in-out infinite alternate; }
.stApp::after { content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background-image:linear-gradient(rgba(8,145,178,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(8,145,178,.08) 1px, transparent 1px);
  background-size:44px 44px; animation:gridmove 30s linear infinite;
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%, #000 15%, transparent 75%); mask-image:radial-gradient(ellipse at 50% 0%, #000 15%, transparent 75%); }
@keyframes aurora { 0% { transform:translate3d(0,0,0) rotate(0) scale(1); } 50% { transform:translate3d(4%,-3%,0) rotate(6deg) scale(1.08); } 100% { transform:translate3d(-4%,3%,0) rotate(-5deg) scale(1.15); } }
@keyframes gridmove { to { background-position:44px 44px, 44px 44px; } }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#FFFFFF 0%,#EEF5FC 55%,#E1EFFA 100%); background-size:100% 180%;
  animation:drift 18s ease-in-out infinite alternate; border-right:1px solid rgba(8,145,178,.22); }
section[data-testid="stSidebar"] * { color:#1E293B !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] > div, section[data-testid="stSidebar"] [data-baseweb="tag"],
section[data-testid="stSidebar"] input { background:#FFFFFF !important; border-color:#CBD8EA !important; }
section[data-testid="stSidebar"] .stButton > button { background:transparent; border:1px solid rgba(8,145,178,.5); color:#0F172A; border-radius:10px; transition:all .25s; }
section[data-testid="stSidebar"] .stButton > button:hover { background:rgba(8,145,178,.1); transform:translateY(-1px); box-shadow:0 0 18px -4px rgba(8,145,178,.45); }
section[data-testid="stSidebar"] [role="slider"] { background:#0891B2 !important; box-shadow:0 0 0 4px rgba(8,145,178,.25); animation:glowring 2.4s ease-in-out infinite; }
section[data-testid="stSidebar"] h3 { text-transform:uppercase; letter-spacing:.09em; font-size:.9rem !important; opacity:.9; margin-top:1rem; padding-top:.9rem; border-top:1px solid rgba(15,23,42,.1); }
section[data-testid="stSidebar"] [data-testid="stElementContainer"] { animation:slidein .45s ease backwards; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(2) { animation-delay:.05s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(3) { animation-delay:.1s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(4) { animation-delay:.15s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(5) { animation-delay:.2s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(6) { animation-delay:.25s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(7) { animation-delay:.3s; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:nth-child(8) { animation-delay:.35s; }
.brand { display:flex; align-items:center; gap:.75rem; padding:.2rem 0 1rem; margin-bottom:.3rem; border-bottom:1px solid rgba(15,23,42,.12); }
.brand .logo { position:relative; width:2.7rem; height:2.7rem; border-radius:12px; display:grid; place-items:center; color:#fff;
  background:linear-gradient(135deg,#06B6D4,#3B82F6); box-shadow:0 6px 18px rgba(34,211,238,.5); animation:bob 4s ease-in-out infinite; }
.brand .logo::after { content:""; position:absolute; inset:-5px; border-radius:16px; border:2px solid transparent;
  border-top-color:#22D3EE; border-right-color:#A78BFA; animation:spin 3s linear infinite; }
.brand b { font-family:'Sora',sans-serif; font-size:1.2rem; display:block; line-height:1.1; }
.brand small { opacity:.7; font-size:.8rem; }

/* ---------- glass panels ---------- */
[class*="st-key-panel"] { position:relative; overflow:hidden; background:var(--panel); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--line); border-radius:18px; padding:1.1rem 1.25rem; box-shadow:0 18px 40px -22px rgba(15,23,42,.18);
  transition:transform .3s ease, box-shadow .3s ease, border-color .3s ease; animation:rise .6s cubic-bezier(.2,.8,.2,1) backwards; }
[class*="st-key-panel"]::before { content:""; position:absolute; inset:0 0 auto 0; height:3px;
  background:linear-gradient(90deg,#06B6D4,#3B82F6,#A78BFA,#3B82F6,#06B6D4); background-size:200% 100%; animation:flow 6s ease-in-out infinite alternate; }
[class*="st-key-panel"]::after { content:""; position:absolute; top:0; bottom:0; left:-40%; width:30%; pointer-events:none;
  background:linear-gradient(100deg,transparent,rgba(34,211,238,.07),transparent); transform:skewX(-20deg); animation:sweep 9s ease-in-out infinite; }
[class*="st-key-panel"]:hover { transform:translateY(-3px); border-color:rgba(8,145,178,.5);
  box-shadow:0 0 30px -8px rgba(8,145,178,.3), 0 26px 46px -22px rgba(15,23,42,.25); }
.st-key-panel_bars, .st-key-panel_explore, .st-key-panel_table, .st-key-panel_inspect, .st-key-panel_data { animation-delay:.05s; }
.st-key-panel_latest, .st-key-panel_stats { animation-delay:.12s; }
.st-key-panel_heat, .st-key-panel_hist { animation-delay:.2s; }
[class*="st-key-panel"] div[data-testid="stMetric"] { background:transparent; border:none; border-left:3px solid var(--accent); padding:.1rem .9rem;
  border-radius:0 12px 12px 0; transition:transform .25s ease, background .25s ease, border-color .25s ease; animation:pop .55s cubic-bezier(.2,.9,.3,1.3) backwards .15s; }
[class*="st-key-panel"] div[data-testid="stMetric"]:hover { transform:translateX(5px); background:rgba(34,211,238,.08); border-left-color:var(--accent3); }
[data-testid="stMetricValue"] { font-family:'Sora',sans-serif; color:var(--ink) !important; text-shadow:none; }
[data-testid="stMetricLabel"] p { text-transform:uppercase; letter-spacing:.06em; font-size:.8rem !important; font-weight:600; color:var(--slate) !important; }
[data-testid="stMetricValue"], .pill, .row b { font-variant-numeric:tabular-nums; }

/* charts reveal with a left-to-right wipe */
[data-testid="stVegaLiteChart"] { animation:wipe 1.1s cubic-bezier(.2,.8,.2,1) backwards .15s; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap:.4rem; border-bottom:1px solid var(--line); overflow-x:auto; scrollbar-width:none; }
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display:none; }
.stTabs [data-baseweb="tab"] { font-weight:600; color:var(--slate); padding:.65rem 1.1rem; border-radius:10px 10px 0 0; white-space:nowrap; transition:background .2s, color .2s; }
.stTabs [data-baseweb="tab"]:hover { background:rgba(34,211,238,.1); color:var(--ink); }
.stTabs [aria-selected="true"] { color:var(--accent); background:linear-gradient(180deg,transparent,rgba(34,211,238,.1)); text-shadow:none; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--accent); height:3px; box-shadow:0 0 14px var(--accent); transition:all .3s cubic-bezier(.4,0,.2,1); }
.stTabs [data-baseweb="tab-panel"] { animation:swap .4s ease; }

/* ---------- inputs & dropdowns (dark) ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, input, textarea { background:#FFFFFF !important; color:var(--ink) !important; border-color:#CBD8EA !important; }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul { background:#FFFFFF !important; color:var(--ink) !important; }
[data-baseweb="popover"] li:hover { background:#EAF3FB !important; }
[data-baseweb="tag"] { background:#DCEBFA !important; }
[data-testid="stExpander"] details { background:var(--panel); border:1px solid var(--line); border-radius:12px; }
input[type="checkbox"], input[type="radio"] { accent-color:var(--accent); }

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:600; transition:all .25s; background:rgba(255,255,255,.9); color:var(--ink); border:1px solid #B9CBE3; }
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-1px); border-color:var(--accent); color:var(--accent); box-shadow:0 0 18px -4px rgba(8,145,178,.4); }
[data-testid="stBaseButton-primary"], button[kind="primary"] { position:relative; overflow:hidden; border:none !important; color:#fff !important;
  background:linear-gradient(135deg,#06B6D4,#3B82F6,#8B5CF6) !important; background-size:200% 200%; animation:flow 4s ease-in-out infinite alternate;
  box-shadow:0 8px 20px -8px rgba(34,211,238,.7); }
[data-testid="stBaseButton-primary"]::after, button[kind="primary"]::after { content:""; position:absolute; top:0; bottom:0; left:-60%; width:40%;
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.4),transparent); transform:skewX(-20deg); transition:left .6s ease; }
[data-testid="stBaseButton-primary"]:hover::after, button[kind="primary"]:hover::after { left:130%; }
[data-testid="stProgress"] div[role="progressbar"] > div > div { background:linear-gradient(90deg,#06B6D4,#3B82F6,#A78BFA,#06B6D4) !important; background-size:200% 100%; animation:flow 1.4s linear infinite; }

/* ---------- content blocks ---------- */
.hint { color:var(--slate); font-size:.88rem; margin:.1rem 0 .6rem; }
.pill { display:inline-block; padding:.12rem .6rem; border-radius:999px; font-weight:600; font-size:.85rem; transition:transform .2s ease, box-shadow .2s ease; }
.pill:hover { transform:scale(1.08); }
.pill.up { background:rgba(5,150,105,.12); color:#059669; box-shadow:0 0 14px -6px #059669; }
.pill.down { background:rgba(225,29,72,.1); color:#E11D48; box-shadow:0 0 14px -6px #E11D48; }
.row { display:flex; justify-content:space-between; align-items:center; padding:.55rem 0; border-bottom:1px solid rgba(15,23,42,.08); border-radius:10px;
  transition:background .2s ease, padding .2s ease; animation:slidein .5s ease backwards; }
.row:nth-child(1){animation-delay:.05s} .row:nth-child(2){animation-delay:.1s} .row:nth-child(3){animation-delay:.15s} .row:nth-child(4){animation-delay:.2s}
.row:nth-child(5){animation-delay:.25s} .row:nth-child(6){animation-delay:.3s} .row:nth-child(7){animation-delay:.35s} .row:nth-child(8){animation-delay:.4s}
.row:nth-child(9){animation-delay:.45s} .row:nth-child(10){animation-delay:.5s} .row:nth-child(11){animation-delay:.55s} .row:nth-child(12){animation-delay:.6s}
.row:last-child { border-bottom:none; }
.row:hover { background:rgba(34,211,238,.08); padding-left:.6rem; padding-right:.6rem; }
.row small { color:var(--slate); display:block; }
.flag { font-size:.75rem; color:var(--amber); background:rgba(217,119,6,.12); padding:.05rem .45rem; border-radius:6px; margin-left:.4rem; animation:blink 2.2s ease-in-out infinite; }
.callout { background:rgba(34,211,238,.08); border-left:4px solid var(--accent); border-radius:10px; padding:.9rem 1.1rem; animation:rise .4s ease; }
.brief { background:rgba(255,255,255,.92); border:1px solid rgba(8,145,178,.3); border-left:4px solid var(--accent); border-radius:12px; padding:1rem 1.2rem; margin-top:.6rem; animation:rise .4s ease; }
.brief .tag { display:inline-block; font-size:.78rem; font-weight:600; color:var(--accent); background:rgba(34,211,238,.12); padding:.1rem .6rem; border-radius:999px; margin-bottom:.5rem; }
.notice { background:rgba(251,191,36,.08); border:1px solid rgba(251,191,36,.35); border-radius:12px; padding:.8rem 1.1rem; margin:.8rem 0 .2rem; animation:rise .5s ease; }
.svgi { width:1.15em; height:1.15em; display:block; }
.ico { display:inline-grid; place-items:center; width:2.1rem; height:2.1rem; margin-right:.6rem; border-radius:10px; font-size:1.1rem; vertical-align:middle; color:var(--accent);
  background:linear-gradient(135deg,rgba(34,211,238,.22),rgba(99,102,241,.28)); border:1px solid rgba(34,211,238,.28); transition:transform .3s cubic-bezier(.3,1.4,.5,1); }
[class*="st-key-panel"]:hover .ico { transform:rotate(-8deg) scale(1.12); }
.live { display:inline-block; width:.62rem; height:.62rem; border-radius:50%; background:var(--green); margin:0 .65rem 0 .7rem; vertical-align:middle; animation:ping 1.8s infinite; }
.fbar { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:.6rem .9rem; margin:.4rem 0 1.1rem; animation:rise .5s ease backwards; }
.fbar .lbl { color:var(--slate); font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em; margin-right:.3rem; }
.fbar .c { background:rgba(34,211,238,.1); color:#0E7490; padding:.2rem .75rem; border-radius:999px; font-weight:600; font-size:.9rem; animation:pop .45s cubic-bezier(.2,.9,.3,1.4) backwards; transition:background .2s, color .2s; }
.fbar .c:nth-child(3){animation-delay:.06s} .fbar .c:nth-child(4){animation-delay:.12s} .fbar .c:nth-child(5){animation-delay:.18s} .fbar .c:nth-child(6){animation-delay:.24s}
.fbar .c:hover { background:var(--accent); color:#fff; }
.empty { text-align:center; padding:2.2rem 1rem; border:1.5px dashed #B9CBE3; border-radius:16px; background:rgba(255,255,255,.6); }
.empty .big { font-size:2.6rem; display:inline-block; color:var(--accent); animation:bob 3.5s ease-in-out infinite; }
.empty .big .svgi { width:1em; height:1em; }
.empty b { display:block; font-family:'Sora',sans-serif; font-size:1.3rem; color:var(--ink); margin:.3rem 0 .2rem; }
.empty p { color:var(--slate); margin:0; }
.footer { margin-top:2.2rem; padding:1.2rem 1.3rem; border-top:1px solid var(--line); color:var(--slate); font-size:.92rem; text-align:center; line-height:1.6; animation:rise .8s ease backwards .3s; }
.footer b { color:var(--ink); }
.footer .dotsep { margin:0 .5rem; opacity:.5; }

/* ---------- live ticker (scrolling strip) ---------- */
.ticker { overflow:hidden; border:1px solid var(--line); border-radius:14px; background:var(--panel); margin:.2rem 0 .9rem; padding:.6rem 0; animation:rise .6s ease backwards .2s;
  -webkit-mask-image:linear-gradient(90deg,transparent,#000 6%,#000 94%,transparent); mask-image:linear-gradient(90deg,transparent,#000 6%,#000 94%,transparent); }
.ticker .track { display:flex; width:max-content; animation:marquee 45s linear infinite; }
.ticker:hover .track { animation-play-state:paused; }
.ticker .it { display:inline-flex; align-items:center; gap:.55rem; white-space:nowrap; font-weight:600; margin-right:2.4rem; font-variant-numeric:tabular-nums; }
.ticker .sym { color:var(--slate); font-size:.8rem; letter-spacing:.1em; }
.ticker .up { color:var(--green); } .ticker .down { color:var(--red); }

/* ---------- scrollbar ---------- */
::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-thumb { background:#B9CBE3; border-radius:10px; border:2px solid transparent; background-clip:content-box; }
::-webkit-scrollbar-thumb:hover { background:#0891B2; background-clip:content-box; border:2px solid transparent; }

/* ---------- keyframes ---------- */
@keyframes swap { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }
@keyframes rise { from { opacity:0; transform:translateY(14px); } to { opacity:1; transform:none; } }
@keyframes bob { 0%,100% { transform:translateY(0); } 50% { transform:translateY(-4px); } }
@keyframes drift { to { background-position:0 100%; } }
@keyframes flow { to { background-position:100% 0; } }
@keyframes slidein { from { opacity:0; transform:translateX(-14px); } to { opacity:1; transform:none; } }
@keyframes pop { from { opacity:0; transform:scale(.7); } to { opacity:1; transform:none; } }
@keyframes ping { 0% { box-shadow:0 0 0 0 rgba(5,150,105,.65); } 70% { box-shadow:0 0 0 9px rgba(5,150,105,0); } 100% { box-shadow:0 0 0 0 rgba(5,150,105,0); } }
@keyframes sweep { 0%,60% { left:-40%; } 100% { left:140%; } }
@keyframes spin { to { transform:rotate(360deg); } }
@keyframes wipe { from { clip-path:inset(0 100% 0 0); opacity:.2; } to { clip-path:inset(0 0 0 0); opacity:1; } }
@keyframes blink { 0%,100% { box-shadow:0 0 0 rgba(251,191,36,0); } 50% { box-shadow:0 0 12px rgba(251,191,36,.55); } }
@keyframes glowring { 0%,100% { box-shadow:0 0 0 4px rgba(34,211,238,.25); } 50% { box-shadow:0 0 0 8px rgba(34,211,238,.08); } }
@keyframes marquee { to { transform:translateX(-50%); } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } }

/* ---------- responsive: Windows browsers, iPhone, iPad ---------- */
html { -webkit-text-size-adjust:100%; font-size:112.5%; }
h1 { font-size:2.4rem !important; }
h3 { font-size:1.55rem !important; }
.hint { font-size:1rem; } .pill { font-size:1rem; } .flag { font-size:.85rem; }
.callout, .brief, .notice { font-size:1.05rem; line-height:1.55; }
.brief .tag { font-size:.9rem; }
.row b { font-size:1.05rem; }
.stTabs [data-baseweb="tab"] { font-size:1.05rem; }
[data-testid="stMetricLabel"] p { font-size:1rem !important; }
[data-testid="stMetricValue"] { font-size:2rem !important; }
[data-testid="stWidgetLabel"] p, .stRadio label p, .stToggle label p { font-size:1rem !important; }
[data-testid="stCaptionContainer"] { font-size:.95rem !important; }
section[data-testid="stSidebar"] h3 { font-size:1.1rem !important; }
@media (max-width: 900px) {
  html { font-size:100%; } h1 { font-size:1.9rem !important; } h3 { font-size:1.3rem !important; }
  .block-container { padding:3.5rem 1rem 2rem; }
  [class*="st-key-panel"] { padding:.85rem .9rem; border-radius:14px; }
  h3 { font-size:1.15rem !important; }
  .stTabs [data-baseweb="tab"] { padding:.55rem .8rem; font-size:.9rem; }
  .stButton > button, .stDownloadButton > button { min-height:44px; }
  input, textarea, [data-baseweb="select"] * { font-size:16px !important; }
}
@media (max-width: 640px) {
  .st-key-panel_stats [data-testid="stColumn"], .st-key-panel_stats [data-testid="column"],
  .st-key-panel_inspect [data-testid="stColumn"], .st-key-panel_inspect [data-testid="column"] { min-width:calc(50% - 1rem) !important; flex:1 1 calc(50% - 1rem) !important; }
  .stDownloadButton > button { width:100%; }
}
@media (hover: none) {
  .stButton > button:hover, .stDownloadButton > button:hover { transform:none; box-shadow:none; }
  .vega-embed, .vega-embed canvas, .vega-embed svg { touch-action:pan-y !important; }
}

/* ---------- animated NYSE vs NSE spread waves ---------- */
[data-testid="stAppViewContainer"]::before { content:""; position:fixed; left:0; bottom:0; z-index:-1; pointer-events:none;
  width:calc(100% + 1200px); height:320px; background:url("__WAVE__") repeat-x 0 0 / 1200px 320px;
  animation:spreadflow 60s linear infinite; }
@keyframes spreadflow { to { transform:translate3d(-1200px,0,0); } }
@media (max-width: 640px) { [data-testid="stAppViewContainer"]::before { opacity:.6; } }
@media (prefers-reduced-motion: reduce) { [data-testid="stAppViewContainer"]::before { animation:none; } }

/* ---------- side panel waves ---------- */
section[data-testid="stSidebar"]::before { content:""; position:absolute; left:0; right:0; bottom:0; height:320px; pointer-events:none;
  background:url("__WAVE__") repeat-x 0 0 / 1200px 320px; animation:sideflow 75s linear infinite; }
[data-testid="stSidebarContent"] { z-index:1; background:transparent !important; }
@keyframes sideflow { to { background-position-x:1200px; } }
@media (prefers-reduced-motion: reduce) { section[data-testid="stSidebar"]::before { animation:none; } }

/* ---------- stock search box: one clean white field, no inner block ---------- */
[data-testid="stMultiSelect"] [role="group"]:has([data-testid="stMultiSelectTagsContainer"]),
[data-testid="stMultiSelect"] [data-baseweb="select"] > div { background:#FFFFFF !important; border:1px solid #CBD8EA !important; }
[data-testid="stMultiSelect"] input { background:transparent !important; border:none !important; box-shadow:none !important; }

/* stock chips: pale blue so the dark sidebar text stays readable (same colour the design already uses) */
[data-testid="stMultiSelect"] [data-tag] { background:#DCEBFA !important; }
[data-testid="stMultiSelect"] [data-tag] * { color:#0F172A !important; }
/* show the API key as dots */
input[aria-label="Gemini API key"] { -webkit-text-security:disc; }

/* ---------- readability ---------- */
[data-testid="stHeader"] { background:rgba(244,248,253,.9) !important; backdrop-filter:blur(8px); }
[data-testid="stTooltipIcon"] svg { color:var(--slate) !important; opacity:1; }
</style>
""".replace("__WAVE__", spread_wave_uri()), unsafe_allow_html=True)

# Native tables are drawn on a canvas, so CSS cannot recolor them. If the Streamlit theme is dark
# (see .streamlit/config.toml), invert them so they match the light dashboard.
if st.get_option("theme.base") == "dark":
    st.markdown("<style>[data-testid='stDataFrame']{filter:invert(.92) hue-rotate(180deg);border-radius:12px;overflow:hidden}</style>",
                unsafe_allow_html=True)


def panel(name: str):
    """A white card. Falls back to a bordered container on older Streamlit versions."""
    try:
        return st.container(key=f"panel_{name}")
    except TypeError:
        return st.container(border=True)


ICONS = {
    "monitor": '<polyline points="3 17 9 11 13 15 21 6"/><polyline points="15 6 21 6 21 12"/>',
    "bars":    '<line x1="5" y1="20" x2="5" y2="12"/><line x1="12" y1="20" x2="12" y2="5"/><line x1="19" y1="20" x2="19" y2="9"/><line x1="3" y1="20" x2="21" y2="20"/>',
    "target":  '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><line x1="3" y1="10" x2="21" y2="10"/><line x1="8" y1="3" x2="8" y2="7"/><line x1="16" y1="3" x2="16" y2="7"/>',
    "trend_down": '<polyline points="3 7 9 13 13 9 21 17"/><polyline points="15 17 21 17 21 11"/>',
    "flag":    '<path d="M5 21V4"/><path d="M5 4h12l-2 4 2 4H5"/>',
    "search":  '<circle cx="11" cy="11" r="7"/><line x1="16.5" y1="16.5" x2="21" y2="21"/>',
    "table":   '<rect x="3" y="4" width="18" height="16" rx="2"/><line x1="3" y1="10" x2="21" y2="10"/><line x1="3" y1="15" x2="21" y2="15"/><line x1="9" y1="4" x2="9" y2="20"/>',
}


def icon(name: str) -> str:
    """Inline line icon (SVG), coloured by the surrounding text colour."""
    return (f"<svg class='svgi' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' "
            f"stroke-linecap='round' stroke-linejoin='round'>{ICONS[name]}</svg>")


def empty_state(icon_name: str, title: str, msg: str):
    st.markdown(f"<div class='empty'><div class='big'>{icon(icon_name)}</div><b>{title}</b><p>{msg}</p></div>",
                unsafe_allow_html=True)

# ============================== DATA LOADING ================================

@st.cache_data(show_spinner="Generating realistic simulation...")
def generate_simulation() -> pd.DataFrame:
    dates = pd.bdate_range(end=datetime.today(), start=datetime.today() - timedelta(days=HISTORY_DAYS))
    n = len(dates)
    rng = np.random.default_rng(42)
    fx = 82.0 + np.cumsum(rng.normal(0.001, 0.04, n))
    frames = []
    for key, meta in STOCKS.items():
        us = rng.uniform(25, 120) * np.cumprod(1 + rng.normal(0.0003, 0.015, n))
        spread = np.zeros(n)                      # mean-reverting gap, like real ADRs
        for i in range(1, n):
            spread[i] = 0.6 * spread[i - 1] + rng.normal(0, 0.007)
        implied = us * fx / meta["ratio"]
        nse = implied / (1 + spread)
        frames.append(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"), "stock_name": key,
            "us_adr_price_usd": us.round(2), "nse_close_inr": nse.round(2),
            "usdinr": fx.round(2), "adr_ratio": meta["ratio"],
            "indian_eq_price": implied.round(2),
            "price_gap_inr": (implied - nse).round(2),
            "price_gap_pct": ((implied - nse) / nse * 100).round(2)}))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(SIM_FILE, index=False)
    return df


@st.cache_data
def load_source(src: str):
    """Returns (dataframe, message). message is set when we had to fall back."""
    if src == "csv":
        if not os.path.exists(CSV_FILE):
            return generate_simulation(), "us_india_stock_gap_ai.csv was not found next to this script, so the simulation is shown."
        df = pd.read_csv(CSV_FILE)
        missing = REQUIRED - set(df.columns)
        if missing:
            return generate_simulation(), f"The CSV is missing columns {sorted(missing)}, so the simulation is shown."
        return df, None
    if os.path.exists(SIM_FILE):
        df = pd.read_csv(SIM_FILE)
        if REQUIRED.issubset(df.columns):
            return df, None
    return generate_simulation(), None


def explain(gap: float, thr: float) -> str:
    """Plain rule-based explanation. No AI involved."""
    mult = abs(gap) / thr if thr else 1
    size = "just over" if mult < 1.25 else "well over" if mult < 2 else "more than double"
    where = "above its Indian share price" if gap > 0 else "below its Indian share price"
    text = (f"After converting currency and share ratio, the US ADR is priced {abs(gap):.2f}% {where}. "
            f"That is {size} your {thr:g}% flag level. ")
    if abs(gap) > 10:
        text += ("Real ADRs rarely drift this far from their home shares, so a gap this wide may point to a "
                 "data issue rather than a market event.")
    else:
        text += ("Gaps like this usually reflect overnight US trading, exchange-rate moves or thin liquidity. "
                 "On paper it looks like an opportunity, but costs, FX risk and settlement rules mean it is "
                 "not guaranteed profit.")
    return text

def explain_for(r, thr: float) -> str:
    return explain(r["price_gap_pct"], thr)

# ================================= GEMINI ===================================
# The only AI feature in this app: a written briefing for one flagged day.

def get_client(api_key: str):
    if not HAS_GENAI:
        return None, "The google-genai package is not installed. Run: pip install google-genai"
    if not api_key:
        return None, "No API key entered."
    try:
        return genai.Client(api_key=api_key), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def build_prompt(stock, date, gap_pct, us_price, nse_price, fx, ratio) -> str:
    implied = us_price * fx / ratio
    diff = implied - nse_price
    return (
        f"You are a financial market analyst reviewing one flagged ADR-NSE price gap for {stock} on {date}.\n\n"
        f"DATA:\n- US ADR price: ${us_price:.2f}\n- USD/INR: {fx:.2f}\n"
        f"- ADR ratio: 1 ADR = {ratio} NSE shares\n"
        f"- ADR-implied NSE price: INR {implied:.2f}\n- NSE close: INR {nse_price:.2f}\n"
        f"- Difference: INR {diff:+.2f}\n- Gap: {gap_pct:+.2f}%\n\n"
        f"RULES: Do not invent numbers. Separate observed data from possible explanations. "
        f"Do not claim any cause as certain. A large theoretical spread is not guaranteed profit. "
        f"If the gap is implausibly large for a liquid ADR (above roughly 10%), say plainly that it may "
        f"indicate a data problem rather than a market event.\n\n"
        f"Answer in exactly this structure:\n\n"
        f"Numerical Analysis:\nState the implied price, NSE price, INR difference and % gap.\n\n"
        f"Market Interpretation:\n2-3 concise sentences on plausible reasons (overnight US trading, FX, "
        f"liquidity, timing, news, regulation, settlement, borrowing limits).\n\n"
        f"Arbitrage View:\nSay whether this is a theoretical arbitrage signal, and why costs, borrowing, "
        f"FX risk, settlement, liquidity and regulation may prevent capturing it.")


def prompt_for(r) -> str:
    return build_prompt(r["label"], f"{r['date']:%Y-%m-%d}", r["price_gap_pct"],
                        r["us_adr_price_usd"], r["nse_close_inr"], r["usdinr"], r["adr_ratio"])


def gemini_briefing(client, prompt: str, max_retries: int = 5) -> str:
    """Calls gemini-3.6-flash. Retries busy-server and rate-limit errors with growing waits."""
    last = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
            text = (resp.text or "").strip()
            if not text:
                raise ValueError("Gemini returned an empty answer.")
            return text
        except Exception as e:
            last, msg = e, str(e)
            if getattr(e, "code", None) == 404 or "NOT_FOUND" in msg:
                raise RuntimeError(f"Model '{MODEL_NAME}' was not found for this API key.") from e
            retryable = (getattr(e, "code", None) in (429, 500, 503, 504)
                         or any(s in msg for s in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "429", "503")))
            if not retryable:
                raise
            time.sleep(min(2 ** attempt + random.random(), 30))
    raise last


def render_brief(text: str) -> str:
    html = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    for h in ("Numerical Analysis", "Market Interpretation", "Arbitrage View", "What to Watch"):
        html = html.replace(f"{h}:", f"<b>{h}</b><br>")
    html = html.replace("\n\n", "<br><br>").replace("\n", "<br>")
    return f"<div class='brief'><span class='tag'>Gemini 3.6 Flash</span><br>{html}</div>"

# ================================ SIDEBAR ===================================

brand_slot = st.sidebar.empty()
st.sidebar.markdown("### Data")
src_choice = st.sidebar.radio("Data source", [v["name"] for v in SOURCES.values()],
                              help="CSV: the file from your EDA folder. Simulation: realistic ADR spreads "
                                   "for the 9 US-listed India-linked stocks.")
src = next(k for k, v in SOURCES.items() if v["name"] == src_choice)
S = SOURCES[src]
UP, DOWN = "ADR premium", "ADR discount"
hero_title = "ADR Spread Monitor"
hero_blurb = "How far US-listed ADRs drift from their NSE share prices, and the days the gap becomes unusual."
brand_slot.markdown(
    f"<div class='brand'><div class='logo'>{icon('monitor')}</div><div><b>ADR Spread</b>"
    f"<small>NYSE vs NSE monitor</small></div></div>",
    unsafe_allow_html=True)
weekdays_only = st.sidebar.toggle("Weekdays only", value=True, help="Hides Saturdays and Sundays.")

raw, load_msg = load_source(src)
if raw is None:
    st.error(load_msg)
    st.stop()
df = raw.copy()
df["date"] = pd.to_datetime(df["date"], errors="coerce")
if df["date"].isna().any():
    st.error("The dataset has invalid dates. Check the CSV or switch to the simulation.")
    st.stop()
df["label"] = df["stock_name"].map(lambda k: STOCKS.get(k, {}).get("label", str(k).replace("_", " ").title()))
df["abs_gap"] = df["price_gap_pct"].abs()
df["side"] = np.where(df["price_gap_pct"] > 0, UP, DOWN)
all_labels = sorted(df["label"].unique())
dmin, dmax = df["date"].min().date(), df["date"].max().date()
if weekdays_only:
    df = df[df["date"].dt.dayofweek < 5]


def K(name):                          # per-source widget keys, so ranges never clash
    return f"{name}_{src}"


default_picked = all_labels

DEFAULTS = {K("thr"): S["thr"], K("picked"): default_picked, K("rng"): (dmin, dmax), K("dir"): "Both"}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
# drop any stock that is no longer in the data (for example after downloading real data)
st.session_state[K("picked")] = [x for x in st.session_state[K("picked")] if x in all_labels]


def reset_filters():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


st.sidebar.markdown("### Filters")
st.sidebar.slider("Flag gaps at or above (%)", 0.5, S["max"], step=S["step"], key=K("thr"),
                  help="A day is flagged when the gap is at least this big.")
st.sidebar.multiselect("Stocks", all_labels, key=K("picked"),
                       placeholder="Type a company name to add it",
                       help=f"{len(all_labels):,} stocks available. Click the box and type to search.")
st.sidebar.slider("Date range", min_value=dmin, max_value=dmax, key=K("rng"), format="MMM YYYY")
st.sidebar.radio("Direction", ["Both", UP, DOWN], key=K("dir"), horizontal=True,
                 help="Premium: ADR costs more than the NSE share. Discount: it costs less.")
st.sidebar.button("Reset filters", on_click=reset_filters)

st.sidebar.markdown("### Market briefings")
brief_mode = st.sidebar.radio("Briefing type", ["Standard (no AI)", "Gemini 3.6 Flash"],
                              help="Standard uses fixed rules. Gemini writes a short analysis for one day "
                                   "at a time, only when you press a button.")
client = None
if brief_mode.startswith("Gemini"):
    env_key = os.environ.get("GEMINI_API_KEY", "")
    # Not type="password": browsers treat that as a login and autofill the box above it. CSS masks it instead.
    key_in = st.sidebar.text_input("Gemini API key", type="default", autocomplete="off",
                                   placeholder="Using GEMINI_API_KEY from environment" if env_key else "",
                                   help="Kept in this session only. Never saved to disk.")
    api_key = key_in or env_key
    if api_key:
        client, err = get_client(api_key)
        if err:
            st.sidebar.error(err)
        else:
            st.sidebar.success(f"Connected to {MODEL_NAME}.")
    else:
        st.sidebar.info("Enter an API key to turn on Gemini briefings.")

st.sidebar.markdown("---")
if st.sidebar.button("Regenerate simulation"):
    if os.path.exists(SIM_FILE):
        os.remove(SIM_FILE)
    st.cache_data.clear()
    st.rerun()
st.sidebar.caption(f"Showing: {S['name']}")

thr = st.session_state[K("thr")]
picked = st.session_state[K("picked")]
rng_dates = st.session_state[K("rng")]
if not isinstance(rng_dates, (tuple, list)) or len(rng_dates) != 2:
    rng_dates = (dmin, dmax)

if not picked:
    st.warning("Pick at least one stock in the sidebar to see results.")
    st.stop()

view = df[df["label"].isin(picked)
          & (df["date"] >= pd.Timestamp(rng_dates[0])) & (df["date"] <= pd.Timestamp(rng_dates[1]))]
if view.empty:
    st.warning("No data in this date range. Widen the range in the sidebar.")
    st.stop()

over = view[view["abs_gap"] >= thr]
flagged = over if st.session_state[K("dir")] == "Both" else over[over["side"] == st.session_state[K("dir")]]

# ================================ HERO ======================================

HERO = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Manrope:wght@400;500;600&display=swap');
*{box-sizing:border-box} body{margin:0;font-family:'Manrope',sans-serif}
.hero{position:relative;overflow:hidden;background:linear-gradient(120deg,#FFFFFF 0%,#E0F2FE 38%,#CFFAFE 75%,#DBEAFE 100%);background-size:200% 200%;animation:shift 14s ease-in-out infinite alternate;border-radius:20px;padding:26px 30px 24px;color:#0F172A;border:1px solid rgba(8,145,178,.3);box-shadow:0 20px 44px -20px rgba(8,145,178,.35),0 0 40px -14px rgba(8,145,178,.2)}
.hero::after{content:"";position:absolute;inset:0;pointer-events:none;background-image:linear-gradient(rgba(8,145,178,.08) 1px,transparent 1px),linear-gradient(90deg,rgba(8,145,178,.08) 1px,transparent 1px);background-size:36px 36px;-webkit-mask-image:linear-gradient(120deg,transparent 35%,#000 100%);mask-image:linear-gradient(120deg,transparent 35%,#000 100%);animation:grid 20s linear infinite}
.hero>*{position:relative;z-index:1}
.hero>canvas#net{position:absolute;inset:0;width:100%;height:100%;z-index:0;pointer-events:none;opacity:.7}
.hero::before{content:"";position:absolute;width:320px;height:320px;right:-70px;top:-120px;border-radius:50%;pointer-events:none;background:radial-gradient(circle,rgba(34,211,238,.28),transparent 70%);animation:floaty 9s ease-in-out infinite alternate}
@keyframes shift{to{background-position:100% 100%}}
@keyframes grid{to{background-position:36px 36px,36px 36px}}
@keyframes floaty{from{transform:translate(0,0) scale(1)}to{transform:translate(-60px,45px) scale(1.25)}}
@keyframes tin{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes shine{to{background-position:200% center}}
@keyframes reveal{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
@keyframes sweep{0%,55%{left:-60%}100%{left:140%}}
.tile{position:relative;overflow:hidden;animation:tin .6s cubic-bezier(.2,.8,.2,1) backwards}
.tile::after{content:"";position:absolute;top:0;bottom:0;left:-60%;width:35%;background:linear-gradient(100deg,transparent,rgba(255,255,255,.6),transparent);transform:skewX(-20deg);animation:sweep 7s ease-in-out infinite;pointer-events:none}
.tile:nth-child(2){animation-delay:.08s}.tile:nth-child(3){animation-delay:.16s}.tile:nth-child(4){animation-delay:.24s}.tile:nth-child(5){animation-delay:.32s}.tile:nth-child(6){animation-delay:.4s}
.tile:nth-child(2)::after{animation-delay:1s}.tile:nth-child(3)::after{animation-delay:2s}.tile:nth-child(4)::after{animation-delay:3s}
.top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
.stamp{font-size:15px;opacity:.8}
.spark{width:100%;height:30px;margin-top:8px;display:block;animation:reveal 1.3s ease backwards .5s}
.delta{font-size:14px;margin-top:4px;opacity:.95;font-weight:600}
.chip{display:inline-flex;align-items:center;gap:8px;background:rgba(255,255,255,.7);border:1px solid rgba(8,145,178,.25);border-radius:999px;padding:5px 14px;font-size:16px;font-weight:500}
.dot{width:8px;height:8px;border-radius:50%;background:#10B981;animation:pulse 1.8s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(16,185,129,.7)}70%{box-shadow:0 0 0 9px rgba(16,185,129,0)}100%{box-shadow:0 0 0 0 rgba(16,185,129,0)}}
h1{font-family:'Sora',sans-serif;font-size:46px;margin:12px 0 6px;letter-spacing:-.02em;background:linear-gradient(90deg,#0F172A 0%,#0E7490 25%,#0F172A 50%,#0E7490 75%,#0F172A 100%);background-size:200% auto;-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;color:transparent;animation:tin .6s ease backwards,shine 6s linear infinite}
p{margin:0;opacity:.88;font-size:19px;max-width:760px;line-height:1.5;animation:tin .7s ease backwards .1s}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-top:22px}
.tile{background:rgba(255,255,255,.7);border:1px solid rgba(8,145,178,.2);border-radius:14px;padding:14px 16px;backdrop-filter:blur(6px);transition:transform .2s,background .2s,box-shadow .2s}
.tile:hover{transform:translateY(-4px);background:#fff;box-shadow:0 14px 30px -12px rgba(15,23,42,.2),0 0 22px -6px rgba(8,145,178,.35)}
.lab{font-size:14px;opacity:.85;text-transform:uppercase;letter-spacing:.08em;font-weight:600}
.val{font-family:'Sora',sans-serif;font-size:44px;font-weight:700;margin:4px 0 2px;font-variant-numeric:tabular-nums}
.sub{font-size:15px;opacity:.9}
.up{color:#059669}.down{color:#E11D48}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
@media (max-width:600px){
 .hero{padding:18px 16px;border-radius:16px}
 h1{font-size:28px} p{font-size:15px}
 .tiles{grid-template-columns:repeat(2,1fr);gap:10px;margin-top:16px}
 .tile{padding:10px 12px} .val{font-size:28px} .sub{font-size:13px} .lab{font-size:12px} .delta{font-size:12px} .spark{height:22px}
}
@media (hover:none){.tile:hover{transform:none}}
</style>
<div class="hero">
  <canvas id="net"></canvas>
  <div class="top"><span class="chip"><span class="dot"></span>__CHIP__</span><span class="stamp">Data through __STAMP__</span></div>
  <h1>__TITLE__</h1>
  <p>__BLURB__</p>
  <div class="tiles" id="tiles"></div>
</div>
<script>
const tiles = __TILES__;
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const fmt = (n,t)=> (t.sign&&n>0?'+':'') + n.toLocaleString('en-US',{minimumFractionDigits:t.dec,maximumFractionDigits:t.dec}) + (t.suffix||'');
const root = document.getElementById('tiles');
const draw=(svg,a)=>{ if(!a||a.length<2) return; const mn=Math.min(...a), mx=Math.max(...a), r=(mx-mn)||1;
  const pts=a.map((v,i)=>[i/(a.length-1)*100, 24-((v-mn)/r)*20]);
  const line=pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1)).join(' ');
  svg.innerHTML=`<path d="${line} L100 28 L0 28 Z" fill="rgba(8,145,178,.14)"/><path d="${line}" fill="none" stroke="rgba(8,145,178,.95)" stroke-width="1.8" vector-effect="non-scaling-stroke"/>`;};
tiles.forEach(t=>{
  const d=document.createElement('div'); d.className='tile';
  d.innerHTML=`<div class="lab">${t.label}</div><div class="val">0</div><div class="sub ${t.tone||''}">${t.sub}</div>${t.delta?`<div class="delta">${t.delta}</div>`:''}<svg class="spark" viewBox="0 0 100 28" preserveAspectRatio="none"></svg>`;
  root.appendChild(d);
  draw(d.querySelector('.spark'),t.spark);
  const el=d.querySelector('.val');
  if(calm){el.textContent=fmt(t.value,t);return;}
  const start=performance.now(), dur=1200;
  const step=now=>{const p=Math.min((now-start)/dur,1), e=1-Math.pow(1-p,3);
    el.textContent=fmt(t.value*e,t); if(p<1)requestAnimationFrame(step);};
  requestAnimationFrame(step);
});
const hero=document.querySelector('.hero');
/* floating particle network behind the hero text */
const cv=document.getElementById('net'), cx=cv.getContext('2d'); let W=0,H=0,P=[];
const sizeNet=()=>{const r=hero.getBoundingClientRect(), dpr=window.devicePixelRatio||1; W=r.width; H=r.height;
  cv.width=W*dpr; cv.height=H*dpr; cx.setTransform(dpr,0,0,dpr,0,0);
  const n=Math.min(70,Math.round(W*H/15000));
  P=Array.from({length:n},()=>({x:Math.random()*W,y:Math.random()*H,vx:(Math.random()-.5)*.4,vy:(Math.random()-.5)*.4,r:Math.random()*1.4+.6}));};
const loop=()=>{cx.clearRect(0,0,W,H);
  for(const p of P){p.x+=p.vx;p.y+=p.vy;if(p.x<0||p.x>W)p.vx*=-1;if(p.y<0||p.y>H)p.vy*=-1;}
  for(let i=0;i<P.length;i++){
    for(let j=i+1;j<P.length;j++){const dx=P[i].x-P[j].x,dy=P[i].y-P[j].y,d=dx*dx+dy*dy;
      if(d<9500){cx.strokeStyle='rgba(8,145,178,'+((1-d/9500)*.35).toFixed(3)+')';cx.lineWidth=.8;cx.beginPath();cx.moveTo(P[i].x,P[i].y);cx.lineTo(P[j].x,P[j].y);cx.stroke();}}
    cx.fillStyle='rgba(8,145,178,.6)';cx.beginPath();cx.arc(P[i].x,P[i].y,P[i].r,0,6.283);cx.fill();}
  requestAnimationFrame(loop);};
if(!calm){sizeNet();loop();}
const fit=()=>{try{window.frameElement.style.height=(hero.offsetHeight+4)+'px'}catch(e){} if(!calm)sizeNet();};
new ResizeObserver(fit).observe(hero); fit();
</script>
"""

widest = view.loc[view["abs_gap"].idxmax()]
share = len(flagged) / max(len(view), 1) * 100
tiles = [
    {"label": "Trading days", "value": int(view["date"].nunique()), "dec": 0,
     "sub": f"{rng_dates[0]:%b %Y} to {rng_dates[1]:%b %Y}"},
    {"label": "Flagged days", "value": int(len(flagged)), "dec": 0,
     "sub": f"{share:.1f}% of stock-days at {thr:g}% or more"},
    {"label": "Average gap size", "value": round(float(view["abs_gap"].mean()), 2), "dec": 2, "suffix": "%",
     "sub": "typical distance from NSE price"},
    {"label": "Widest gap", "value": float(widest["price_gap_pct"]), "dec": 2, "suffix": "%", "sign": True,
     "sub": f"{widest['label']}, {widest['date']:%d %b %Y}",
     "tone": "up" if widest["price_gap_pct"] > 0 else "down"},
]
chip = "Synthetic data, not live prices"
stamp = f"{view['date'].max():%d %b %Y}"

# monthly series feed the sparklines and the "vs prior month" lines in the hero tiles
_vm = view.assign(month=view["date"].dt.to_period("M"))
_mon_days = _vm.groupby("month")["date"].nunique()
_mon_flag = (flagged.assign(month=flagged["date"].dt.to_period("M")).groupby("month").size()
             .reindex(_mon_days.index, fill_value=0))
_mon_avg = _vm.groupby("month")["abs_gap"].mean()
_mon_wide = _vm.groupby("month")["abs_gap"].max()


def _delta(sr):
    sr = sr.dropna()
    if len(sr) < 2 or sr.iloc[-2] == 0:
        return ""
    ch = (sr.iloc[-1] - sr.iloc[-2]) / abs(sr.iloc[-2]) * 100
    return f"{'Up' if ch >= 0 else 'Down'} {abs(ch):.1f}% vs prior month"


for _t, _sr in zip(tiles, (_mon_days, _mon_flag, _mon_avg, _mon_wide)):
    _t["spark"] = [round(float(x), 2) for x in _sr.tail(24)]
    if _t["label"] != "Trading days":
        _t["delta"] = _delta(_sr)
hero_html = (HERO.replace("__TILES__", json.dumps(tiles)).replace("__CHIP__", chip).replace("__STAMP__", stamp)
             .replace("__TITLE__", hero_title).replace("__BLURB__", hero_blurb))
if hasattr(st, "iframe"):          # newer Streamlit: components.html is being retired
    st.iframe(hero_html, height=460)
else:
    components.html(hero_html, height=460)

# scrolling ticker of each stock's latest gap (pure CSS marquee)
_tk = view.sort_values("date").groupby("label").tail(1).sort_values("abs_gap", ascending=False).head(30)
_items = "".join(
    f"<span class='it'><span class='sym'>{STOCKS.get(r['stock_name'], {}).get('us', r['label'])}</span>"
    f"<span>{r['label']}</span><span class='{'up' if r['price_gap_pct'] > 0 else 'down'}'>"
    f"{'+' if r['price_gap_pct'] > 0 else '-'} {r['price_gap_pct']:+.2f}%</span></span>"
    for _, r in _tk.iterrows())
st.markdown(f"<div class='ticker'><div class='track'>{_items}{_items}</div></div>", unsafe_allow_html=True)

if load_msg:
    st.warning(load_msg)
median_gap = float(view["abs_gap"].median())
if median_gap > 10:
    st.markdown(
        f"<div class='notice'><b>Heads up about this data.</b> The typical gap here is {median_gap:.0f}%, and the "
        f"ADR and NSE prices in this file move independently of each other, so most days look flagged. Real ADRs "
        f"usually stay within a few percent. Switch to <b>Realistic simulation</b> in the sidebar for "
        f"meaningful flags, or raise the flag level.</div>", unsafe_allow_html=True)
    st.write("")

_dir = st.session_state[K("dir")]
st.markdown(
    f"<div class='fbar'><span class='lbl'>Active filters</span>"
    f"<span class='c'>{len(picked)} stock{'s' if len(picked) != 1 else ''}</span>"
    f"<span class='c'>{rng_dates[0]:%b %Y} to {rng_dates[1]:%b %Y}</span>"
    f"<span class='c'>Flag at {thr:g}% or more</span><span class='c'>{_dir}</span>"
    f"<span class='c'>{'Weekdays only' if weekdays_only else 'All days'}</span></div>",
    unsafe_allow_html=True)

# ============================ CHART HELPERS =================================


def finish(chart):
    return (chart.configure_view(strokeWidth=0, fill="rgba(15,23,42,0.02)")
            .configure_axis(grid=True, gridColor="#E2E8F0", gridDash=[2, 3], domain=False, tickColor="#E2E8F0",
                            labelColor=SLATE, titleColor=SLATE, labelFont="Manrope", titleFont="Manrope",
                            labelFontSize=14, titleFontSize=15, titleFontWeight=600)
            .configure_legend(orient="bottom", labelColor=SLATE, titleColor=SLATE, labelFont="Manrope",
                              labelFontSize=14, titleFontSize=14)
            .configure(background="transparent"))


SIDE_COLORS = alt.Scale(domain=[UP, DOWN], range=[GREEN, RED])

# ================================= TABS =====================================

tab_over, tab_explore, tab_days, tab_brief, tab_data = st.tabs(
    ["Overview", "Stock explorer", "Flagged days", "Briefings", "Data and export"])

# ------------------------------- OVERVIEW -----------------------------------
with tab_over:
    left, right = st.columns([3, 2], gap="medium")
    with left:
        with panel("bars"):
            st.markdown(f"### <span class='ico'>{icon('bars')}</span>Which stocks get flagged most?", unsafe_allow_html=True)
            st.markdown("<div class='hint'>Hover a bar for the exact count.</div>", unsafe_allow_html=True)
            counts = flagged.groupby(["label", "side"]).size().reset_index(name="days")
            n_all = counts["label"].nunique()
            if n_all > 15:      # keep the chart readable when many stocks are selected
                keep = counts.groupby("label")["days"].sum().nlargest(15).index
                counts = counts[counts["label"].isin(keep)]
            if counts.empty:
                empty_state("target", "No flagged days", "Lower the flag level in the sidebar to see more.")
            else:
                totals = (counts.groupby("label", as_index=False)["days"].sum()
                          .rename(columns={"days": "total"}).sort_values("total", ascending=False))
                order = totals["label"].tolist()
                max_total = float(totals["total"].max())
                xscale = alt.Scale(domain=[0, max_total * 1.15], nice=False, zero=True)
                yenc = alt.Y("label:N", sort=order, title=None,
                             scale=alt.Scale(paddingInner=0.35, paddingOuter=0.15),
                             axis=alt.Axis(labelLimit=220, ticks=False, labelPadding=10, labelFontSize=14,
                                           labelColor=INK, grid=False))
                bars = alt.Chart(counts).mark_bar(cornerRadius=3, stroke=PANEL, strokeWidth=1.5).encode(
                    y=yenc,
                    x=alt.X("days:Q", stack="zero", scale=xscale, title="Flagged days",
                            axis=alt.Axis(tickMinStep=1, format="d", grid=True)),
                    color=alt.Color("side:N", scale=SIDE_COLORS, title=None,
                                    legend=alt.Legend(orient="bottom", symbolType="square", symbolSize=140)),
                    order=alt.Order("side:N", sort="ascending"),
                    tooltip=[alt.Tooltip("label:N", title="Stock"), alt.Tooltip("side:N", title="Side"),
                             alt.Tooltip("days:Q", title="Days", format=",d")])
                labels = alt.Chart(totals).mark_text(align="left", baseline="middle", dx=8, fontSize=13,
                                                     fontWeight=700, color=INK).encode(
                    y=alt.Y("label:N", sort=order, title=None),
                    x=alt.X("total:Q", scale=xscale, title=None),
                    text=alt.Text("total:Q", format=",d"))
                chart_bars = alt.layer(bars, labels).properties(height=max(240, 40 * len(order)))
                st.altair_chart(finish(chart_bars), width="stretch", theme=None)
                if n_all > 15:
                    st.caption(f"Showing the 15 most-flagged of {n_all} stocks.")
    with right:
        with panel("latest"):
            st.markdown("### <span class='live'></span>Latest reading", unsafe_allow_html=True)
            st.markdown("<div class='hint'>Most recent day in your range.</div>", unsafe_allow_html=True)
            last = view.sort_values("date").groupby("label").tail(1).sort_values("abs_gap", ascending=False)
            if len(last) > 12:
                st.markdown(f"<div class='hint'>Showing the 12 biggest of {len(last)} stocks.</div>",
                            unsafe_allow_html=True)
                last = last.head(12)
            html = ""
            for _, r in last.iterrows():
                cls = "up" if r["price_gap_pct"] > 0 else "down"
                tag = "<span class='flag'>flagged</span>" if r["abs_gap"] >= thr else ""
                html += (f"<div class='row'><div><b>{r['label']}</b>{tag}<small>{r['date']:%d %b %Y}</small></div>"
                         f"<span class='pill {cls}'>{r['price_gap_pct']:+.2f}%</span></div>")
            st.markdown(html, unsafe_allow_html=True)

    with panel("heat"):
        st.markdown(f"### <span class='ico'>{icon('calendar')}</span>When did gaps get wide?", unsafe_allow_html=True)
        st.markdown("<div class='hint'>Each square is one month. Darker means a bigger average gap.</div>",
                    unsafe_allow_html=True)
        _hv = view
        if view["label"].nunique() > 25:      # keep the heatmap readable
            _hv = view[view["label"].isin(view.groupby("label")["abs_gap"].mean().nlargest(25).index)]
        heat = (_hv.assign(month=view["date"].dt.to_period("M").dt.to_timestamp())
                .groupby(["month", "label"], as_index=False)["abs_gap"].mean())
        hm = alt.Chart(heat).mark_rect(cornerRadius=3, stroke=PANEL, strokeWidth=1.5).encode(
            x=alt.X("month:T", title=None, timeUnit="yearmonth"),
            y=alt.Y("label:N", title=None),
            color=alt.Color("abs_gap:Q", scale=alt.Scale(range=["#E0F2FE", "#7DD3FC", "#0891B2", "#0C4A6E"]), title="Avg gap (%)"),
            tooltip=[alt.Tooltip("label:N", title="Stock"),
                     alt.Tooltip("month:T", title="Month", format="%b %Y"),
                     alt.Tooltip("abs_gap:Q", title="Avg gap %", format=".2f")]).properties(height=max(220, 24 * _hv["label"].nunique()))
        st.altair_chart(finish(hm), width="stretch", theme=None)
        if view["label"].nunique() > 25:
            st.caption(f"Showing the 25 stocks with the biggest average gap, out of {view['label'].nunique()}.")

# --------------------------- STOCK EXPLORER ---------------------------------
with tab_explore:
    c1, c2, c3 = st.columns([3, 2, 2])
    stock_label = (c1.radio("Stock", picked, horizontal=True) if len(picked) <= 8
                   else c1.selectbox("Stock (type to search)", sorted(picked)))
    freq_name = c2.radio("Detail level", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True,
                         help="Weekly and monthly smooth out day-to-day noise.")
    show_marks = c3.toggle("Mark flagged points", value=True)

    sdf = view[view["label"] == stock_label].sort_values("date")
    key = sdf["stock_name"].iloc[0]
    meta = STOCKS.get(key, {})
    freq = {"Daily": None, "Weekly": "W", "Monthly": "MS"}[freq_name]
    series = (sdf[["date", "price_gap_pct"]].copy() if freq is None else
              sdf.set_index("date")["price_gap_pct"].resample(freq).mean().dropna().reset_index())
    series["price_gap_pct"] = series["price_gap_pct"].round(2)

    with panel("explore"):
        st.markdown(f"### <span class='ico'>{icon('monitor')}</span>{stock_label}: {freq_name.lower()} gap", unsafe_allow_html=True)
        _what = (f"{meta.get('us', '?')} in the US vs {meta.get('nse')} on NSE "
                 f"(1 ADR = {meta.get('ratio', '?')} NSE shares). " if meta.get("nse") else
                 f"{meta.get('us', '?')} in the US; no NSE listing, so the India-side price is a simulated "
                 f"reference (share ratio {meta.get('ratio', '?')}). ")
        st.markdown(f"<div class='hint'>{_what}Drag to pan, scroll to zoom, "
                    f"double-click to reset.</div>", unsafe_allow_html=True)

        lo = min(series["price_gap_pct"].min(), -thr) * 1.15
        hi = max(series["price_gap_pct"].max(), thr) * 1.15
        ysc = alt.Scale(domain=[lo, hi])
        yenc = alt.Y("price_gap_pct:Q", title="Gap (%)", scale=ysc)
        base = alt.Chart(series).encode(x=alt.X("date:T", title=None))
        area = base.mark_area(
            interpolate="monotone",
            color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                               stops=[alt.GradientStop(color="rgba(8,145,178,0.02)", offset=0),
                                      alt.GradientStop(color="rgba(8,145,178,0.30)", offset=1)])
        ).encode(y=yenc)
        line = base.mark_line(color=ACCENT, strokeWidth=2.2, interpolate="monotone").encode(y=yenc)

        nearest = alt.selection_point(nearest=True, on="mouseover", fields=["date"], empty=False)
        hover = base.mark_rule(color=SLATE, strokeWidth=1).encode(
            opacity=alt.condition(nearest, alt.value(0.5), alt.value(0)),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                     alt.Tooltip("price_gap_pct:Q", title="Gap %", format="+.2f")]).add_params(nearest)
        dot = base.mark_circle(size=110, color=ACCENT, stroke=PANEL, strokeWidth=2).encode(
            y=yenc, opacity=alt.condition(nearest, alt.value(1), alt.value(0)))

        guides = alt.Chart(pd.DataFrame({"y": [thr, -thr]})).mark_rule(
            color=AMBER, strokeDash=[6, 4], strokeWidth=1.5).encode(y=alt.Y("y:Q", scale=ysc))
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#94A3B8").encode(y=alt.Y("y:Q", scale=ysc))

        layers = [area, zero, guides, line]
        if show_marks and len(series) <= 600:        # markers get noisy on very long daily series
            layers.append(base.transform_filter(
                (alt.datum.price_gap_pct >= thr) | (alt.datum.price_gap_pct <= -thr)
            ).mark_circle(size=70, stroke=PANEL, strokeWidth=1.5).encode(
                y=yenc, color=alt.condition(alt.datum.price_gap_pct > 0, alt.value(GREEN), alt.value(RED))))
        layers += [hover, dot]
        chart = alt.layer(*layers).properties(height=340).interactive(bind_y=False)
        st.altair_chart(finish(chart), width="stretch", theme=None)
        st.caption(f"Amber dashed lines are your flag level. Green dots: {UP}. Red dots: {DOWN}. "
                   "Flag dots are hidden on long daily views; choose Weekly or Monthly to see them.")

    with panel("stats"):
        a, b, c, d = st.columns(4)
        a.metric("Days tracked", f"{len(sdf):,}")
        b.metric("Days flagged", f"{int((sdf['abs_gap'] >= thr).sum()):,}")
        c.metric("Average gap size", f"{sdf['abs_gap'].mean():.2f}%")
        d.metric("Time at a premium", f"{(sdf['price_gap_pct'] > 0).mean() * 100:.0f}%")

    with panel("hist"):
        st.markdown(f"### <span class='ico'>{icon('trend_down')}</span>How common is each gap size?", unsafe_allow_html=True)
        st.markdown("<div class='hint'>Bars outside the amber flag level are the days you would flag.</div>",
                    unsafe_allow_html=True)
        span = float(sdf["price_gap_pct"].max() - sdf["price_gap_pct"].min())
        step = max(0.25, round(span / 60, 2))
        hist = alt.Chart(sdf).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("price_gap_pct:Q", bin=alt.Bin(step=step), title="Gap (%)"),
            y=alt.Y("count():Q", title="Days"),
            color=alt.condition((alt.datum.price_gap_pct >= thr) | (alt.datum.price_gap_pct <= -thr),
                                alt.value(AMBER), alt.value("#3B82F6")),
            tooltip=[alt.Tooltip("count():Q", title="Days")]).properties(height=200)
        st.altair_chart(finish(hist), width="stretch", theme=None)

# ----------------------------- FLAGGED DAYS ---------------------------------
with tab_days:
    if flagged.empty:
        empty_state("target", "No flagged days", "No days cross the flag level with these filters. Lower the level or widen the date range.")
    else:
        f1, f2 = st.columns([2, 3])
        order = f1.radio("Sort by", ["Largest gap", "Most recent"], horizontal=True)
        top_n = (f2.slider("How many days to show", 5, min(100, len(flagged)), min(25, len(flagged)))
                 if len(flagged) > 5 else len(flagged))

        ev = (flagged.sort_values("abs_gap", ascending=False) if order == "Largest gap"
              else flagged.sort_values("date", ascending=False)).head(top_n).reset_index(drop=True)

        with panel("table"):
            st.markdown(f"### <span class='ico'>{icon('flag')}</span>{len(ev)} flagged days", unsafe_allow_html=True)
            show = pd.DataFrame({
                "Date": ev["date"].dt.strftime("%d %b %Y"), "Stock": ev["label"],
                "Gap (%)": ev["price_gap_pct"], "Gap size": ev["abs_gap"], "Side": ev["side"]})
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "Gap (%)": st.column_config.NumberColumn(format="%+.2f"),
                "Gap size": st.column_config.ProgressColumn(
                    min_value=0, max_value=float(ev["abs_gap"].max()), format="%.2f"),
            })

        st.caption("To read or write a market briefing for a day, open the Briefings tab.")

# ------------------------------- BRIEFINGS ----------------------------------
with tab_brief:
    if flagged.empty:
        empty_state("target", "No flagged days", "No days cross the flag level with these filters. Lower the level or widen the date range.")
    else:
        if brief_mode.startswith("Gemini"):
            st.markdown("<div class='hint'>Gemini briefings are on. Pick a day, then press the button. "
                        "Use the box at the bottom to brief several days at once.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<div class='hint'>Showing standard briefings. Choose Gemini 3.6 Flash under "
                        "Market briefings in the sidebar for AI-written ones.</div>",
                        unsafe_allow_html=True)
        g1, g2 = st.columns([2, 3])
        b_order = g1.radio("Sort by", ["Largest gap", "Most recent"], horizontal=True, key="brief_order")
        b_top = (g2.slider("How many days to choose from", 5, min(100, len(flagged)),
                           min(25, len(flagged)), key="brief_top")
                 if len(flagged) > 5 else len(flagged))

        ev = (flagged.sort_values("abs_gap", ascending=False) if b_order == "Largest gap"
              else flagged.sort_values("date", ascending=False)).head(b_top).reset_index(drop=True)

        with panel("inspect"):
            st.markdown(f"### <span class='ico'>{icon('search')}</span>Inspect one day", unsafe_allow_html=True)
            pick = st.selectbox(
                "Choose a day", list(ev.index),
                format_func=lambda i: f"{ev.loc[i, 'date']:%d %b %Y}  |  {ev.loc[i, 'label']}  |  "
                                      f"{ev.loc[i, 'price_gap_pct']:+.2f}%")
            r = ev.loc[pick]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ADR price", f"${r['us_adr_price_usd']:,.2f}")
            m2.metric("USD/INR", f"{r['usdinr']:.2f}")
            m3.metric("ADR in rupees", f"₹{r['indian_eq_price']:,.2f}",
                      help=f"ADR price × USD/INR ÷ {int(r['adr_ratio'])} shares per ADR")
            m4.metric("NSE close", f"₹{r['nse_close_inr']:,.2f}",
                      delta=f"{r['price_gap_inr']:+,.2f} gap", delta_color="off")

            st.markdown("**Market briefing**")
            day_key = f"{r['stock_name']}|{r['date']:%Y-%m-%d}|{r['price_gap_pct']:.2f}"
            briefs = st.session_state.setdefault("briefs", {})

            if not brief_mode.startswith("Gemini"):
                st.markdown(f"<div class='callout'>{explain_for(r, thr)}</div>",
                            unsafe_allow_html=True)
                st.caption("Standard briefing, written from fixed rules. Choose Gemini 3.6 Flash under "
                           "Market briefings in the sidebar for a written analysis.")
            else:
                if st.button("Write Gemini briefing", type="primary", key="gen_one"):
                    if not client:
                        st.warning("Gemini is not connected. Add your API key in the sidebar.")
                    else:
                        with st.spinner("Asking Gemini 3.6 Flash. Busy servers are retried automatically..."):
                            try:
                                briefs[day_key] = gemini_briefing(client, prompt_for(r))
                            except Exception as e:
                                st.error(f"Gemini could not write this briefing ({type(e).__name__}): {e}")
                if day_key in briefs:
                    st.markdown(render_brief(briefs[day_key]), unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='callout'>{explain_for(r, thr)}</div>",
                                unsafe_allow_html=True)
                    st.caption("This is the standard explanation. Press the button for a Gemini briefing.")

                with st.expander("Write briefings for several days at once"):
                    st.caption(f"Makes one Gemini call per day, pausing {API_CALL_DELAY_SEC:g} second between "
                               "calls. Days you already briefed are reused, not called again.")
                    n_bulk = st.number_input("How many of the days listed above", 1, min(30, len(ev)),
                                             min(5, len(ev)))
                    if st.button("Run bulk briefings", key="gen_bulk"):
                        if not client:
                            st.error("Gemini is not connected. Add your API key in the sidebar.")
                        else:
                            bar, status, fails, rows = st.progress(0.0), st.empty(), 0, []
                            batch = ev.head(int(n_bulk))
                            for i, (_, b) in enumerate(batch.iterrows()):
                                k2 = f"{b['stock_name']}|{b['date']:%Y-%m-%d}|{b['price_gap_pct']:.2f}"
                                status.text(f"Day {i + 1} of {len(batch)}: {b['label']}, {b['date']:%d %b %Y}")
                                if k2 not in briefs:
                                    try:
                                        briefs[k2] = gemini_briefing(client, prompt_for(b))
                                        fails = 0
                                        time.sleep(API_CALL_DELAY_SEC)
                                    except Exception:
                                        fails += 1
                                        if fails >= MAX_CONSECUTIVE_FAILURES:
                                            status.warning(f"{fails} failures in a row. Stopped early.")
                                            break
                                if k2 in briefs:
                                    rows.append({"Date": f"{b['date']:%d %b %Y}", "Stock": b["label"],
                                                 "Gap (%)": b["price_gap_pct"], "Briefing": briefs[k2]})
                                bar.progress((i + 1) / len(batch))
                            if rows:
                                status.text(f"Finished. {len(rows)} briefings ready.")
                                out = pd.DataFrame(rows)
                                st.dataframe(out, hide_index=True, width="stretch")
                                st.download_button("Download briefings (CSV)",
                                                   out.to_csv(index=False).encode("utf-8"),
                                                   file_name="gemini_briefings.csv", mime="text/csv")

# ------------------------------ DATA / EXPORT -------------------------------
with tab_data:
    with panel("data"):
        st.markdown(f"### <span class='ico'>{icon('table')}</span>Your filtered data", unsafe_allow_html=True)
        st.markdown(f"<div class='hint'>{len(view):,} rows after filters.</div>", unsafe_allow_html=True)
        cols = ["date", "label", "us_adr_price_usd", "usdinr", "indian_eq_price", "nse_close_inr",
                "price_gap_inr", "price_gap_pct"]
        names = {"date": "Date", "label": "Stock", "us_adr_price_usd": "ADR (USD)", "usdinr": "USD/INR",
                 "indian_eq_price": "ADR in INR", "nse_close_inr": "NSE close (INR)",
                 "price_gap_inr": "Gap (INR)", "price_gap_pct": "Gap (%)"}
        table = view[cols].rename(columns=names)
        table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(table, hide_index=True, width="stretch", height=380)
        ftable = flagged[cols].rename(columns=names)
        ftable["Date"] = ftable["Date"].dt.strftime("%Y-%m-%d")
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("Download filtered data (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="adr_gap_data.csv", mime="text/csv")
        d2.download_button("Download flagged days (CSV)", ftable.to_csv(index=False).encode("utf-8"),
                           file_name="adr_flagged_days.csv", mime="text/csv")

_foot1 = ("Prices are synthetic, not live market data. A day is flagged when the FX-adjusted ADR-implied price "
          "differs from the NSE close by at least your flag level.")
st.markdown(
    f"<div class='footer'><b>{hero_title}</b><span class='dotsep'>•</span>Source: {S['name']}"
    f"<span class='dotsep'>•</span>Data through {view['date'].max():%d %b %Y}<br>"
    f"{_foot1} Gemini briefings are written by an AI model "
    "and are not investment advice.</div>", unsafe_allow_html=True)