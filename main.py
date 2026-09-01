import os
import json
import io
import time
import smtplib
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import yfinance as yf
import pandas as pd
import numpy as np
import requests

# ==============================================================================
# CONFIGURATION & SETTINGS
# ==============================================================================
TOTAL_CAPITAL = 50000.0
MAX_SLOTS = 2
CAPITAL_PER_SLOT = TOTAL_CAPITAL / MAX_SLOTS
ST_PERIOD = 10
ST_MULTIPLIER = 3.0
LOOKBACK_ROC = 63  

STATE_FILE = "paper_portfolio.json"

ENABLE_EMAIL = False  # Set to True when ready
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465
SENDER_EMAIL = os.environ.get("EMAIL_USER", "")
SENDER_PASSWORD = os.environ.get("EMAIL_PASS", "")
RECEIVER_EMAIL = SENDER_EMAIL

# ==============================================================================
# STATE MANAGEMENT
# ==============================================================================
def load_portfolio_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    else:
        initial_state = {
            "cash": TOTAL_CAPITAL,
            "total_portfolio_value": TOTAL_CAPITAL,
            "active_positions": {},
            "pending_orders": [],  
            "trade_log": [],
        }
        with open(STATE_FILE, 'w') as f:
            json.dump(initial_state, f, indent=4)
        return initial_state

def save_portfolio_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)

# ==============================================================================
# SUPERTREND ENGINE
# ==============================================================================
def compute_supertrend(df_high, df_low, df_close, period=10, multiplier=3.0):
    hl2 = (df_high + df_low) / 2.0
    tr = np.maximum(
        df_high - df_low,
        np.maximum(abs(df_high - df_close.shift(1)), abs(df_low - df_close.shift(1)))
    )
    atr = tr.rolling(period).mean()
    basic_ub = hl2 + (multiplier * atr)
    basic_lb = hl2 - (multiplier * atr)

    st_val = pd.DataFrame(index=df_close.index, columns=df_close.columns, dtype=float)
    st_dir = pd.DataFrame(index=df_close.index, columns=df_close.columns, dtype=int)

    for col in df_close.columns:
        c = df_close[col].values
        b_ub = basic_ub[col].values
        b_lb = basic_lb[col].values
        f_ub = np.zeros(len(c))
        f_lb = np.zeros(len(c))
        direction = np.zeros(len(c), dtype=int)
        st = np.zeros(len(c))

        for i in range(period, len(c)):
            if b_lb[i] > f_lb[i - 1] or c[i - 1] < f_lb[i - 1]:
                f_lb[i] = b_lb[i]
            else:
                f_lb[i] = f_lb[i - 1]

            if b_ub[i] < f_ub[i - 1] or c[i - 1] > f_ub[i - 1]:
                f_ub[i] = b_ub[i]
            else:
                f_ub[i] = f_ub[i - 1]

            if i == period:
                direction[i] = 1 if c[i] > f_ub[i] else -1
                st[i] = f_lb[i] if direction[i] == 1 else f_ub[i]
            else:
                prev_dir = direction[i - 1]
                if prev_dir == 1:
                    if c[i] < f_lb[i]:
                        direction[i] = -1
                        st[i] = f_ub[i]
                    else:
                        direction[i] = 1
                        st[i] = f_lb[i]
                else:
                    if c[i] > f_ub[i]:
                        direction[i] = 1
                        st[i] = f_lb[i]
                    else:
                        direction[i] = -1
                        st[i] = f_ub[i]

        st_val[col] = st
        st_dir[col] = direction

    return st_val, st_dir

# ==============================================================================
# DATA FETCHING & TIME SYNC
# ==============================================================================
print("Loading portfolio state...")
state = load_portfolio_state()

print("Fetching Nifty 500 universe from NSE...")
headers = {'User-Agent': 'Mozilla/5.0'}
res = requests.get("https://archives.nseindia.com/content/indices/ind_nifty500list.csv", headers=headers, timeout=10)
df_symbols = pd.read_csv(io.StringIO(res.text))
col = [c for c in df_symbols.columns if 'symbol' in c.lower()][0]
tickers = [str(s).strip() + ".NS" for s in df_symbols[col].dropna() if str(s).strip() != ""]

print(f"Downloading market data for {len(tickers)} stocks...")
batch_size = 80
dfs = []
for i in range(0, len(tickers), batch_size):
    b = tickers[i:i + batch_size]
    try:
        d = yf.download(b, period="6mo", interval="1d", auto_adjust=True, progress=False)
        dfs.append(d)
    except Exception:
        pass
    time.sleep(0.3)

raw_df = pd.concat(dfs, axis=1)
valid_tickers = [t for t in tickers if t in raw_df['Close'].columns and raw_df['Close'][t].dropna().shape[0] > 70]

c_df = raw_df['Close'][valid_tickers].ffill()
h_df = raw_df['High'][valid_tickers].ffill()
l_df = raw_df['Low'][valid_tickers].ffill()
o_df = raw_df['Open'][valid_tickers].ffill()

st_vals, st_dirs = compute_supertrend(h_df, l_df, c_df, ST_PERIOD, ST_MULTIPLIER)
roc_3m = c_df.pct_change(LOOKBACK_ROC, fill_method=None)

# ---> THE FIX: Sync exactly with the latest market candle date <---
latest_dt = c_df.index[-1]
latest_date_str = latest_dt.strftime("%Y-%m-%d")
print(f"Latest Market Data Detected For: {latest_date_str}")

# ==============================================================================
# 1. EXECUTE PENDING ORDERS (STRICTLY ON NEXT DAY'S OPEN)
# ==============================================================================
new_pending = []
newly_executed = []

for order in state.get("pending_orders", []):
    # Only execute if the market has actually generated a new daily candle
    if latest_date_str > order["signal_date"]:
        ticker = order["full_ticker"]
        if ticker in o_df.columns and len(state["active_positions"]) < MAX_SLOTS:
            actual_open_price = float(o_df[ticker].loc[latest_dt])
            
            if np.isnan(actual_open_price) or actual_open_price <= 0:
                new_pending.append(order) # Data glitch, try again later
                continue
                
            allocated = min(CAPITAL_PER_SLOT, state["cash"])
            shares = int(allocated // actual_open_price)
            
            if shares > 0 and state["cash"] >= (shares * actual_open_price):
                state["cash"] -= (shares * actual_open_price)
                
                state["active_positions"][ticker] = {
                    "entry_date": latest_date_str,
                    "entry_price": round(actual_open_price, 2),
                    "shares": shares,
                    "last_st_sl": order["supertrend_sl"] # ST boundary from the signal day
                }
                newly_executed.append(f"{ticker} @ ₹{actual_open_price:.2f}")
    else:
        # Market hasn't moved to the next day yet. Keep the order pending.
        new_pending.append(order)

state["pending_orders"] = new_pending

# ==============================================================================
# 2. PROCESS STOP LOSS / TRAILING EXITS
# ==============================================================================
closed_today = []
for ticker in list(state["active_positions"].keys()):
    pos = state["active_positions"][ticker]
    
    # Do not exit a trade on the exact same day we entered it unless it's a massive intraday crash
    if pos["entry_date"] == latest_date_str and not len(newly_executed) > 0:
        continue

    curr_close = float(c_df[ticker].loc[latest_dt])
    curr_open = float(o_df[ticker].loc[latest_dt])
    curr_low = float(l_df[ticker].loc[latest_dt])
    curr_dir = int(st_dirs[ticker].loc[latest_dt])
    latest_st = float(st_vals[ticker].loc[latest_dt])
    
    exit_price = None
    exit_reason = None
    
    if curr_dir == -1:
        exit_price = curr_open if curr_open < pos["last_st_sl"] else curr_close
        exit_reason = "Supertrend Flipped Red"
    elif curr_open <= pos["last_st_sl"]:
        exit_price = curr_open
        exit_reason = "Gap Down Below ST"
    elif curr_low <= pos["last_st_sl"]:
        exit_price = pos["last_st_sl"]
        exit_reason = "Trailing SL Breached"
        
    if exit_price is not None:
        pnl = (exit_price - pos["entry_price"]) * pos["shares"]
        pnl_pct = (exit_price / pos["entry_price"] - 1) * 100
        state["cash"] += (pos["shares"] * exit_price)
        
        trade_record = {
            "ticker": ticker.replace(".NS", ""),
            "entry_date": pos["entry_date"],
            "exit_date": latest_date_str,
            "entry_price": pos["entry_price"],
            "exit_price": round(exit_price, 2),
            "shares": pos["shares"],
            "pnl": round(pnl, 2),
            "return_pct": round(pnl_pct, 2),
            "exit_reason": exit_reason
        }
        state["trade_log"].append(trade_record)
        closed_today.append(trade_record)
        del state["active_positions"][ticker]
    else:
        # Update trailing Stop Loss
        pos["last_st_sl"] = round(latest_st, 2)
        pos["current_price"] = round(curr_close, 2)
        pos["unrealized_pnl"] = round((curr_close - pos["entry_price"]) * pos["shares"], 2)

# ==============================================================================
# 3. SCAN NEW SIGNALS (FOR TOMORROW)
# ==============================================================================
open_slots = MAX_SLOTS - len(state["active_positions"])
screener_candidates = []

for ticker in valid_tickers:
    c_dir = int(st_dirs[ticker].loc[latest_dt])
    c_roc = float(roc_3m[ticker].loc[latest_dt]) * 100.0
    c_price = float(c_df[ticker].loc[latest_dt])
    c_st = float(st_vals[ticker].loc[latest_dt])
    
    if c_dir == 1 and c_roc > 0 and ticker not in state["active_positions"]:
        screener_candidates.append({
            "ticker": ticker.replace(".NS", ""),
            "full_ticker": ticker,
            "ltp": round(c_price, 2),
            "roc_3m": round(c_roc, 2),
            "supertrend_sl": round(c_st, 2)
        })

df_screen = pd.DataFrame(screener_candidates).sort_values(by="roc_3m", ascending=False).reset_index(drop=True)

# Generate pending orders
if open_slots > 0 and not df_screen.empty:
    for _, row in df_screen.head(open_slots).iterrows():
        # Prevent re-adding the same signal if it's already pending
        if not any(o["ticker"] == row["ticker"] for o in state["pending_orders"]):
            state["pending_orders"].append({
                "ticker": row["ticker"],
                "full_ticker": row["full_ticker"],
                "signal_date": latest_date_str, # Ties the order to today's date
                "est_close_price": row["ltp"],
                "supertrend_sl": row["supertrend_sl"],
                "roc_3m": row["roc_3m"]
            })

# Wrap up accounting
unrealized_sum = sum(p["shares"] * float(c_df[t].loc[latest_dt]) for t, p in state["active_positions"].items() if t in c_df)
state["total_portfolio_value"] = round(state["cash"] + unrealized_sum, 2)

save_portfolio_state(state)

# ==============================================================================
# CONSOLE LOG & EMAIL OUTPUT
# ==============================================================================
print("\n" + "="*85)
print(f"             PORTFOLIO STATUS AS OF: {latest_date_str}")
print("="*85)
print(f"Total Portfolio Value : ₹{state['total_portfolio_value']:,.2f}")
print(f"Available Cash        : ₹{state['cash']:,.2f}")
print(f"Active Slots Filled   : {len(state['active_positions'])} / {MAX_SLOTS}")
print("="*85)

if newly_executed:
    print("\n[✔] EXECUTED TODAY AT OPEN:")
    for ex in newly_executed: print(f"  - {ex}")

if state["pending_orders"]:
    print("\n[🔔] PENDING ORDERS (Waiting for next trading day Open):")
    print(pd.DataFrame(state["pending_orders"])[["ticker", "signal_date", "est_close_price", "supertrend_sl"]].to_string(index=False))

if state["active_positions"]:
    print("\n[💼] ACTIVE OPEN POSITIONS:")
    pos_summary = [
        {"Ticker": t.replace(".NS", ""), "Entry Date": p["entry_date"], "Entry": p["entry_price"], "LTP": p.get("current_price"), "Shares": p["shares"], "Trailing SL": p["last_st_sl"], "PnL (₹)": p.get("unrealized_pnl")}
        for t, p in state["active_positions"].items()
    ]
    print(pd.DataFrame(pos_summary).to_string(index=False))
