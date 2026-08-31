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
# CONFIGURATION & ENVIRONMENT SETUP
# ==============================================================================
TOTAL_CAPITAL = 50000.0
MAX_SLOTS = 2
CAPITAL_PER_SLOT = TOTAL_CAPITAL / MAX_SLOTS  # 925,000 per slot
ST_PERIOD = 10
ST_MULTIPLIER = 3.0
LOOKBACK_ROC = 63  # 3-Month (~63 trading days)

# Local state file for GitHub Actions workspace persistence
STATE_FILE = "paper_portfolio.json"

# Email credentials sourced securely from GitHub Actions Secrets
ENABLE_EMAIL = True
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465
SENDER_EMAIL = os.environ.get("EMAIL_USER", "")
SENDER_PASSWORD = os.environ.get("EMAIL_PASS", "")
RECEIVER_EMAIL = SENDER_EMAIL  # Sends daily report to your own inbox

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
            "last_run_date": None
        }
        with open(STATE_FILE, 'w') as f:
            json.dump(initial_state, f, indent=4)
        return initial_state

def save_portfolio_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)

# ==============================================================================
# SUPERTREND & DATA ENGINE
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
# EXECUTION LOGIC
# ==============================================================================
print("Loading portfolio state...")
state = load_portfolio_state()
today_str = datetime.now().strftime("%Y-%m-%d")

print("Fetching Nifty 500 universe from NSE...")
headers = {'User-Agent': 'Mozilla/5.0'}
res = requests.get("https://archives.nseindia.com/content/indices/ind_nifty500list.csv", headers=headers, timeout=10)
df_symbols = pd.read_csv(io.StringIO(res.text))
col = [c for c in df_symbols.columns if 'symbol' in c.lower()][0]
tickers = [str(s).strip() + ".NS" for s in df_symbols[col].dropna() if str(s).strip() != ""]

print(f"Downloading daily market data for {len(tickers)} stocks...")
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

st_vals, st_dirs = compute_supertrend(h_df, l_df, c_df, ST_PERIOD, ST_MULTIPLIER)
roc_3m = c_df.pct_change(LOOKBACK_ROC, fill_method=None)

# Process Exits
closed_today = []
for ticker in list(state["active_positions"].keys()):
    pos = state["active_positions"][ticker]
    curr_close = c_df[ticker].iloc[-1]
    curr_low = l_df[ticker].iloc[-1]
    curr_dir = st_dirs[ticker].iloc[-1]
    latest_st = st_vals[ticker].iloc[-1]
    
    exit_price = None
    exit_reason = None
    
    if curr_dir == -1:
        exit_price = curr_close
        exit_reason = "Supertrend Flipped Red"
    elif curr_low <= pos["last_st_sl"]:
        exit_price = min(curr_close, pos["last_st_sl"])
        exit_reason = "Trailing SL Breached"
        
    if exit_price is not None:
        pnl = (exit_price - pos["entry_price"]) * pos["shares"]
        pnl_pct = (exit_price / pos["entry_price"] - 1) * 100
        state["cash"] += (pos["shares"] * exit_price)
        
        trade_record = {
            "ticker": ticker.replace(".NS", ""),
            "entry_date": pos["entry_date"],
            "exit_date": today_str,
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
        pos["last_st_sl"] = round(float(latest_st), 2)
        pos["current_price"] = round(float(curr_close), 2)
        pos["unrealized_pnl"] = round((curr_close - pos["entry_price"]) * pos["shares"], 2)
        pos["unrealized_pnl_pct"] = round((curr_close / pos["entry_price"] - 1) * 100, 2)

# Scan Momentum Leaderboard
open_slots = MAX_SLOTS - len(state["active_positions"])
screener_candidates = []

for ticker in valid_tickers:
    c_dir = st_dirs[ticker].iloc[-1]
    c_roc = roc_3m[ticker].iloc[-1] * 100.0
    c_price = c_df[ticker].iloc[-1]
    c_st = st_vals[ticker].iloc[-1]
    
    if c_dir == 1 and c_roc > 0 and ticker not in state["active_positions"]:
        screener_candidates.append({
            "ticker": ticker.replace(".NS", ""),
            "ltp": round(c_price, 2),
            "roc_3m": round(c_roc, 2),
            "supertrend_sl": round(c_st, 2),
            "risk_pct": round(((c_price - c_st) / c_price) * 100, 2)
        })

df_screen = pd.DataFrame(screener_candidates).sort_values(by="roc_3m", ascending=False).reset_index(drop=True)

pending_orders = []
if open_slots > 0 and not df_screen.empty:
    for _, row in df_screen.head(open_slots).iterrows():
        allocated = min(CAPITAL_PER_SLOT, state["cash"])
        shares = int(allocated // row["ltp"])
        if shares > 0:
            pending_orders.append({
                "ticker": row["ticker"],
                "est_price": row["ltp"],
                "shares": shares,
                "est_cost": round(shares * row["ltp"], 2),
                "supertrend_sl": row["supertrend_sl"],
                "roc_3m": row["roc_3m"]
            })

state["pending_orders"] = pending_orders
unrealized_sum = sum(p["shares"] * c_df[t].iloc[-1] for t, p in state["active_positions"].items() if t in c_df)
state["total_portfolio_value"] = round(state["cash"] + unrealized_sum, 2)
state["last_run_date"] = today_str

save_portfolio_state(state)

# ==============================================================================
# EMAIL DISPATCHER
# ==============================================================================
if ENABLE_EMAIL and SENDER_EMAIL and SENDER_PASSWORD:
    subject = f"\U0001F4CA Nifty 500 Daily Briefing - {today_str} | Value: \u20B9{state['total_portfolio_value']:,.2f}"
    
    html = f"""
    <html>
    <body style="font-family: Arial, sans-serif;">
        <h2>\U0001F4C8 Swing Momentum Paper Trading (2 Slots)</h2>
        <p><b>Portfolio Value:</b> \u20B9{state['total_portfolio_value']:,.2f} | <b>Cash:</b> \u20B9{state['cash']:,.2f}</p>
    """
    
    if state["pending_orders"]:
        html += "<h3>\U0001F514 Actionable Orders for Tomorrow Open</h3><ul>"
        for o in state["pending_orders"]:
            html += f"<li>Buy <b>{o['ticker']}</b> (~\u20B9{o['est_price']}, Qty: {o['shares']}, Trailing SL: \u20B9{o['supertrend_sl']})</li>"
        html += "</ul>"
    
    html += "<h3>\U0001F4BC Active Positions</h3>"
    if state["active_positions"]:
        html += "<ul>"
        for t, p in state["active_positions"].items():
            html += f"<li><b>{t.replace('.NS','')}</b>: Entry \u20B9{p['entry_price']} | Current \u20B9{p.get('current_price')} | Stop Loss \u20B9{p['last_st_sl']}</li>"
        html += "</ul>"
    else:
        html += "<p><i>No active positions. 100% Cash.</i></p>"
        
    html += "<h3>\U0001F3C6 Top 3 Momentum Candidates</h3>"
    html += df_screen.head(3)[["ticker", "ltp", "roc_3m", "supertrend_sl"]].to_html(index=False)
    html += "</body></html>"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg.attach(MIMEText(html, "html"))

    try:
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        print("Daily email report sent successfully.")
    except Exception as e:
        print(f"Email failed: {e}")
