import os
import io
import json
import smtplib
import warnings
from datetime import datetime, timezone, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import requests
import numpy as np
import pandas as pd
import yfinance as yf
from nse_direct import get_direct_nse_feed

warnings.filterwarnings("ignore")

# ==========================================
# 1. LOCKED STRATEGY PARAMETERS (4_FIP_Sortino_R2 + 200SMA & 12% 50SMA + LIQUIDCASE)
# ==========================================
INITIAL_CAPITAL = 50000.0
MAX_SLOTS = 5
HOLD_RANK_CUTOFF = 8
MIN_SLOT_FILL_PCT = 0.25        # Min trade = 25% of a slot (₹2,500 initially)
RISK_PCT = 0.05                 # 5% max loss per trade (incl. charges)
MAX_GAP_UP_PCT = 0.03           # Skip if morning open gaps up > 3%

MIN_LISTED_BARS = 252
TURNOVER_FLOOR_CR = 15.0
DEPLOY_ON_FIRST_RUN = True

# NSE Equity Delivery & Liquid ETF Charges (Zero-Brokerage)
VAR_CHARGE_RATE = 0.00223       # ~0.223% round-trip
DP_CHARGE_PER_SELL = 15.34      # ₹13 + 18% GST per sell
ETF_VAR_CHARGE_RATE = 0.00012   # ~0.012% ETF round-trip
MIN_LIQUID_PARK_RS = 5000.0

STATE_FILE = "fip_state.json"
TRADES_CSV = "fip_trades.csv"
CONSTITUENTS_CSV = "constituents.csv"
LIQUID_TICKER = "LIQUIDCASE.NS"


# ==========================================
# 2. STATE PERSISTENCE HELPERS
# ==========================================
def load_state():
    if not os.path.exists(TRADES_CSV):
        pd.DataFrame(columns=[
            "Symbol", "Signal_Date", "Entry_Date", "Exit_Date", "Cal_Days",
            "Qty", "Entry_Price", "Exit_Price", "Invested", "Charges",
            "Net_PnL", "Return_Pct", "Exit_Reason", "Outcome"
        ]).to_csv(TRADES_CSV, index=False)

    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            st = json.load(f)
            st.setdefault("last_open_exec_date", st.get("last_processed_date"))
            st.setdefault("last_eod_scan_date", st.get("last_processed_date"))
            st.setdefault("liq_units", 0)
            st.setdefault("liq_cost_basis", 0.0)
            st.setdefault("last_rebalance_month", None)
            st.setdefault("last_nifty_close", st.get("nifty_start_close"))
            return st
    return {
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "liq_units": 0,
        "liq_cost_basis": 0.0,
        "realized_pnl": 0.0,
        "total_charges": 0.0,
        "last_open_exec_date": None,
        "last_eod_scan_date": None,
        "last_processed_date": None,
        "last_rebalance_month": None,
        "nifty_start_close": None,
        "last_nifty_close": None,
        "positions": {},
        "pending_sells": [],
        "pending_buys": [],
        "equity_history": []
    }


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def append_trade_csv(record):
    df_row = pd.DataFrame([record])
    write_header = not os.path.exists(TRADES_CSV)
    df_row.to_csv(TRADES_CSV, mode="a", header=write_header, index=False)


# ==========================================
# 3. FETCH NIFTY SMALLCAP 100 CONSTITUENTS, NIFTY & LIQUID ETF
# ==========================================
def get_constituents():
    url = "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap100list.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://www.niftyindices.com/"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        df_list = pd.read_csv(io.StringIO(resp.text))
        symbols = sorted([
            f"{s.strip().upper()}.NS"
            for s in df_list["Symbol"].dropna().unique()
            if "DUMMY" not in str(s).upper()
        ])
        if len(symbols) >= 80:
            pd.DataFrame({"Symbol": symbols}).to_csv(CONSTITUENTS_CSV, index=False)
            return symbols
    except Exception as e:
        print(f"NSE live fetch skipped ({e}); falling back to cached CSV.")

    if os.path.exists(CONSTITUENTS_CSV):
        return pd.read_csv(CONSTITUENTS_CSV)["Symbol"].dropna().tolist()
    return []


def get_fallback_nifty():
    try:
        nifty_df = yf.download("^NSEI", period="10d", auto_adjust=False, progress=False)
        if not nifty_df.empty:
            ns = nifty_df["Close"]["^NSEI"].dropna() if isinstance(nifty_df.columns, pd.MultiIndex) else nifty_df["Close"].dropna()
            ns.index = pd.to_datetime(ns.index).tz_localize(None)
            return ns.index[-1].strftime("%Y-%m-%d"), float(ns.iloc[-1])
    except Exception:
        pass
    return None, None


def get_liquidcase_prices(stock_dfs):
    if LIQUID_TICKER in stock_dfs and len(stock_dfs[LIQUID_TICKER]) >= 1:
        row = stock_dfs[LIQUID_TICKER].iloc[-1]
        return float(row["Open"]), float(row["Close"])
    try:
        hist = yf.download(LIQUID_TICKER, period="5d", auto_adjust=False, progress=False)
        if isinstance(hist.columns, pd.MultiIndex):
            o_val = float(hist["Open"][LIQUID_TICKER].dropna().iloc[-1])
            c_val = float(hist["Close"][LIQUID_TICKER].dropna().iloc[-1])
        else:
            o_val = float(hist["Open"].dropna().iloc[-1])
            c_val = float(hist["Close"].dropna().iloc[-1])
        if o_val > 0 and c_val > 0:
            return o_val, c_val
    except Exception as e:
        print(f"LIQUIDCASE fallback fetch failed: {e}")
    return None, None


# ==========================================
# 4. 4_FIP_SORTINO_R2 + 200-SMA & 50-SMA + ATR(14)
# ==========================================
def compute_indicators(df):
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    vol = df["Volume"].values
    n = len(df)

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    def wilder_rma(arr, period):
        rma = np.full(n, np.nan)
        if n < period:
            return rma
        rma[period - 1] = np.mean(arr[:period])
        alpha = 1.0 / period
        for i in range(period, n):
            rma[i] = alpha * arr[i] + (1.0 - alpha) * rma[i - 1]
        return rma

    close_s = pd.Series(close)
    daily_ret = close_s.pct_change()

    atr_14 = wilder_rma(tr, 14)
    sma_50 = close_s.rolling(50, min_periods=50).mean().values
    sma_200 = close_s.rolling(200, min_periods=200).mean().values

    ret_12m_1m = (close_s.shift(21).values / close_s.shift(252).values) - 1.0
    ret_6m_1w = (close_s.shift(5).values / close_s.shift(126).values) - 1.0
    neg_ret = daily_ret.where(daily_ret < 0, 0.0)
    downside_vol_6m = np.sqrt((neg_ret ** 2).rolling(126, min_periods=90).mean().values) * np.sqrt(252)
    fip_126 = daily_ret.rolling(126, min_periods=90).apply(lambda x: (x > 0).mean() - (x < 0).mean(), raw=True).values

    log_c = np.log(np.where(close > 0, close, np.nan))
    r2_126 = np.full(n, np.nan)
    x_grid = np.arange(126, dtype=float)
    x_mean = x_grid.mean()
    x_var = np.sum((x_grid - x_mean) ** 2)
    for i in range(125, n):
        y = log_c[i - 125:i + 1]
        if not np.any(np.isnan(y)):
            y_mean = y.mean()
            y_var = np.sum((y - y_mean) ** 2)
            if y_var > 0:
                cov = np.sum((x_grid - x_mean) * (y - y_mean))
                r2_126[i] = (cov ** 2) / (x_var * y_var)

    turnover_cr = pd.Series((close * np.where(vol > 0, vol, np.nan)) / 1e7)
    med_turnover_60d = turnover_cr.rolling(60, min_periods=30).median().values

    out = df.copy()
    out["Date_OK"] = np.arange(n) >= MIN_LISTED_BARS
    out["Med_Turnover_Cr"] = med_turnover_60d
    out["ATR_14"] = atr_14
    out["SMA_50"] = sma_50
    out["SMA_200"] = sma_200
    out["Ret_12M_1M"] = ret_12m_1m
    out["Ret_6M_1W"] = ret_6m_1w
    out["Downside_Vol_6M"] = downside_vol_6m
    out["FIP_126"] = fip_126
    out["R2_126"] = r2_126
    return out


def score_sortino_r2(row):
    c = float(row["Close"])
    if any(np.isnan(row[k]) for k in ["SMA_200", "Ret_12M_1M", "Ret_6M_1W", "Downside_Vol_6M", "FIP_126", "R2_126"]):
        return None
    if c <= float(row["SMA_200"]) or row["Downside_Vol_6M"] <= 0:
        return None
    if float(row["Ret_12M_1M"]) > 0 and float(row["Ret_6M_1W"]) > 0 and float(row["FIP_126"]) > 0:
        mom_blend = 0.5 * float(row["Ret_12M_1M"]) + 0.5 * float(row["Ret_6M_1W"])
        return (mom_blend / float(row["Downside_Vol_6M"])) * float(row["FIP_126"]) * (0.5 + 0.5 * float(row["R2_126"]))
    return None


# ==========================================
# 5. HTML EMAIL REPORT BUILDER
# ==========================================
def fmt_pnl(val, pct=None):
    color = "#22c55e" if val >= 0 else "#ef4444"
    pct_str = f" ({pct:+.2f}%)" if pct is not None else ""
    return f'<span style="color:{color}; font-weight:600;">₹{val:,.2f}{pct_str}</span>'


def build_email_html(mode_label, overview, pos_rows, executed_today, tomorrow_sells, tomorrow_buys, active_slots, is_intraday, is_rebalance_eod):
    if pos_rows:
        rows_html = ""
        for r in pos_rows:
            stop_str = f"₹{r['sma50_stop']:,.2f} / ₹{r['sma200']:,.2f}" if r["sma200"] > 0 else "Updates at EOD"
            rows_html += f"""
            <tr style="border-bottom: 1px solid #334155;">
                <td style="padding: 8px 6px; font-weight: 700;">{r['symbol']}</td>
                <td style="padding: 8px 6px;">₹{r['entry']:,.2f}</td>
                <td style="padding: 8px 6px;">₹{r['cmp']:,.2f}</td>
                <td style="padding: 8px 6px;">{r['qty']}</td>
                <td style="padding: 8px 6px;">{stop_str}</td>
                <td style="padding: 8px 6px;">{fmt_pnl(r['unr_pnl'], r['unr_pct'])}</td>
            </tr>
            """
        positions_section = f"""
        <table style="width:100%; border-collapse:collapse; font-size:13px; text-align:left; margin-top:8px;">
            <thead>
                <tr style="background-color:#334155; color:#f8fafc;">
                    <th style="padding:8px 6px;">Stock</th>
                    <th style="padding:8px 6px;">Entry</th>
                    <th style="padding:8px 6px;">CMP</th>
                    <th style="padding:8px 6px;">Qty</th>
                    <th style="padding:8px 6px;">12% 50SMA / 200SMA</th>
                    <th style="padding:8px 6px;">Unrealized P&amp;L</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        """
    else:
        positions_section = '<p style="color:#94a3b8; font-size:14px;">No active stock positions.</p>'

    if executed_today:
        exec_items = "".join(f"<li style='margin-bottom:4px;'>{line}</li>" for line in executed_today)
        executed_section = f"<ul style='padding-left:20px; font-size:14px;'>{exec_items}</ul>"
    else:
        executed_section = '<p style="font-size:14px;">No new trades executed on this run.</p>'

    if is_intraday:
        action_plan_html = """
        <p style="font-size:14px; color:#94a3b8; margin:6px 0;">
            <em>Market Open — Direct NSE Live CMP Refresh:</em> Portfolio values updated with live NSE prices. Final EOD close, daily SMA stops &amp; monthly FIP ranks will lock after market close (3:35 PM IST).
        </p>
        """
    else:
        sell_str = (
            f'<span style="color:#ef4444; font-weight:600;">{", ".join(s["symbol"].replace(".NS","") + " (" + s["reason"] + ")" for s in tomorrow_sells)}</span>'
            if tomorrow_sells else "None"
        )
        free_slots_tomorrow = MAX_SLOTS - (active_slots - len(tomorrow_sells))
        if tomorrow_buys:
            buy_names = ", ".join(b["symbol"].replace(".NS", "") for b in tomorrow_buys)
            if free_slots_tomorrow <= 0:
                status_note = f'<span style="color:#f59e0b; font-weight:600;">(Will be skipped tomorrow: {MAX_SLOTS}/{MAX_SLOTS} Slots Full)</span>'
            elif len(tomorrow_buys) > free_slots_tomorrow:
                status_note = f'<span style="color:#22c55e;">(Top {free_slots_tomorrow} will fill tomorrow; {len(tomorrow_buys) - free_slots_tomorrow} will skip)</span>'
            else:
                status_note = f'<span style="color:#22c55e;">({free_slots_tomorrow} slot(s) open tomorrow)</span>'
            buy_str = f"{buy_names} {status_note}"
        else:
            buy_str = "None (Next rebalance on 1st trading day of month)" if not is_rebalance_eod else "None"

        action_plan_html = f"""
        <p style="font-size:14px; margin:6px 0;"><strong>SELL ORDERS:</strong> {sell_str}</p>
        <p style="font-size:14px; margin:6px 0;"><strong>BUY ORDERS:</strong> {buy_str}</p>
        """

    return f"""
    <html>
    <body style="margin:0; padding:16px; background-color:#0f172a; font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; color:#f1f5f9;">
        <div style="max-width:640px; margin:0 auto; background-color:#1e293b; border-radius:10px; padding:20px; border:1px solid #334155;">
            <h2 style="margin-top:0; font-size:20px; color:#f8fafc;">FIP SC100 Portfolio Overview <span style="font-size:12px; color:#38bdf8;">[{mode_label}]</span></h2>
            <ul style="font-size:14px; line-height:1.7; padding-left:20px; margin-bottom:20px;">
                <li><strong>Total Equity:</strong> ₹{overview['total_equity']:,.2f} ({overview['total_ret_pct']:+.2f}% vs. Nifty {overview['nifty_ret_pct']:+.2f}%)</li>
                <li><strong>LIQUIDCASE + Cash:</strong> ₹{overview['liq_val']:,.2f} ({overview['liq_units']} units) + ₹{overview['cash']:,.2f} cash</li>
                <li><strong>Unrealized P&amp;L:</strong> {fmt_pnl(overview['unrealized_pnl'])}</li>
                <li><strong>Total Net Realized Profit:</strong> {fmt_pnl(overview['realized_pnl'])}</li>
                <li><strong>Active Slots:</strong> {active_slots} / {MAX_SLOTS}</li>
            </ul>

            <h3 style="font-size:16px; color:#f8fafc; margin-bottom:6px;">1. Active Stockwise Positions</h3>
            {positions_section}

            <h3 style="font-size:16px; color:#f8fafc; margin-top:22px; margin-bottom:6px;">2. Executed Today (At Open)</h3>
            {executed_section}

            <h3 style="font-size:16px; color:#f8fafc; margin-top:22px; margin-bottom:6px;">3. Next Session Action Plan (At Open)</h3>
            {action_plan_html}
        </div>
    </body>
    </html>
    """


def send_email(subject, html_body):
    sender = os.environ.get("EMAIL_USER")
    password = os.environ.get("EMAIL_PASS")
    recipients_raw = os.environ.get("EMAIL_RECEIVERS", sender)

    if not sender or not password:
        print("Email secrets (EMAIL_USER / EMAIL_PASS) not found; skipping email send.")
        return

    if recipients_raw.strip().startswith("["):
        recipients = [r.strip() for r in json.loads(recipients_raw) if r.strip()]
    else:
        recipients = [r.strip() for r in recipients_raw.split(",") if r.strip()]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(html_body, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.sendmail(sender, recipients, msg.as_string())
    print(f"FIP SC100 report emailed to {recipients}")


# ==========================================
# 6. MAIN DAILY PAPER-TRADING ENGINE (DIRECT NSE + AUTO-DEPLOY)
# ==========================================
def run():
    state = load_state()

    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    today_ist_str = ist_now.strftime("%Y-%m-%d")
    ist_mins = ist_now.hour * 60 + ist_now.minute
    is_weekday = ist_now.weekday() < 5

    # 1. Direct NSE Feed First (Live API + Official UDiFF EOD Bhavcopy)
    latest_date_str, latest_nifty_close, nse_quotes, feed_src = get_direct_nse_feed()

    if not latest_date_str or not latest_nifty_close or latest_nifty_close <= 0:
        yf_date, yf_nifty = get_fallback_nifty()
        if not latest_date_str:
            latest_date_str = yf_date
        if (not latest_nifty_close or latest_nifty_close <= 0) and yf_nifty:
            latest_nifty_close = yf_nifty

    if not latest_date_str:
        print("No NSE or Yahoo data returned; exiting.")
        return

    latest_market_dt = pd.to_datetime(latest_date_str)
    print(f"FIP Session Date: {latest_date_str} | Source: {feed_src} | NSE Quotes Loaded: {len(nse_quotes)}")

    if state["nifty_start_close"] is None and latest_nifty_close and latest_nifty_close > 0:
        state["nifty_start_close"] = latest_nifty_close
    if latest_nifty_close and latest_nifty_close > 0:
        state["last_nifty_close"] = latest_nifty_close
    else:
        latest_nifty_close = state.get("last_nifty_close") or state["nifty_start_close"] or 1.0

    market_is_open = (
        is_weekday
        and (latest_date_str == today_ist_str)
        and ((9 * 60 + 15) <= ist_mins <= (15 * 60 + 35))
    )
    is_intraday = market_is_open

    is_empty_undeployed = (
        DEPLOY_ON_FIRST_RUN
        and len(state["positions"]) == 0
        and len(state.get("pending_buys", [])) == 0
    )
    need_morning_exec = (state.get("last_open_exec_date") != latest_date_str)
    need_eod_scan = (not is_intraday) and (
        (state.get("last_eod_scan_date") != latest_date_str) or is_empty_undeployed
    )

    if need_eod_scan:
        tickers = get_constituents()
        all_symbols = sorted(list(set(tickers + list(state["positions"].keys()) + [LIQUID_TICKER])))
        dl_period = "18mo"
    else:
        queued_syms = [s["symbol"] for s in state.get("pending_sells", [])] + [b["symbol"] for b in state.get("pending_buys", [])]
        all_symbols = sorted(list(set(list(state["positions"].keys()) + queued_syms + [LIQUID_TICKER])))
        dl_period = "5d"

    stock_dfs = {}
    if all_symbols:
        raw = yf.download(all_symbols, period=dl_period, group_by="ticker", auto_adjust=False, progress=False, threads=True)
        for sym in all_symbols:
            try:
                df_s = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
                df_s = df_s.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                df_s.index = pd.to_datetime(df_s.index).tz_localize(None)

                # Upsert today's official NSE candle directly onto historical DataFrame
                if sym in nse_quotes:
                    q = nse_quotes[sym]
                    new_row = pd.DataFrame([{
                        "Open": q["Open"],
                        "High": q["High"],
                        "Low": q["Low"],
                        "Close": q["Close"],
                        "Volume": q["Volume"],
                    }], index=[latest_market_dt])
                    df_s = df_s[df_s.index < latest_market_dt]
                    df_s = pd.concat([df_s, new_row])

                if len(df_s) >= 1 and df_s.index[-1] == latest_market_dt:
                    if need_eod_scan and sym != LIQUID_TICKER and len(df_s) > 252:
                        stock_dfs[sym] = compute_indicators(df_s)
                    else:
                        stock_dfs[sym] = df_s
            except Exception:
                continue

    liq_open, liq_close = get_liquidcase_prices(stock_dfs)
    executed_today = []

    if need_morning_exec:
        for sell_item in state.get("pending_sells", []):
            sym = sell_item["symbol"] if isinstance(sell_item, dict) else sell_item
            reason = sell_item.get("reason", "Signal_Exit") if isinstance(sell_item, dict) else "Signal_Exit"
            if sym not in state["positions"] or sym not in stock_dfs:
                continue
            pos = state["positions"].pop(sym)
            today_open = float(stock_dfs[sym].iloc[-1]["Open"])
            qty = pos["qty"]
            buy_val = pos["invested"]
            sell_val = qty * today_open

            sell_charge = sell_val * (VAR_CHARGE_RATE / 2.0) + DP_CHARGE_PER_SELL
            total_charges = pos["buy_charge"] + sell_charge
            net_pnl = (sell_val - buy_val) - total_charges
            ret_pct = (net_pnl / buy_val) * 100.0

            state["cash"] += (sell_val - sell_charge)
            state["realized_pnl"] += net_pnl
            state["total_charges"] += total_charges

            entry_dt = datetime.strptime(pos["entry_date"], "%Y-%m-%d")
            cal_days = max(1, (latest_market_dt - entry_dt).days)

            append_trade_csv({
                "Symbol": sym.replace(".NS", ""),
                "Signal_Date": pos["signal_date"],
                "Entry_Date": pos["entry_date"],
                "Exit_Date": latest_date_str,
                "Cal_Days": cal_days,
                "Qty": qty,
                "Entry_Price": round(pos["entry_price"], 2),
                "Exit_Price": round(today_open, 2),
                "Invested": round(buy_val, 2),
                "Charges": round(total_charges, 2),
                "Net_PnL": round(net_pnl, 2),
                "Return_Pct": round(ret_pct, 2),
                "Exit_Reason": reason,
                "Outcome": "WIN" if net_pnl > 0 else "LOSS"
            })

            executed_today.append(
                f"<strong>SELL {sym.replace('.NS', '')}</strong> [{reason}]: {qty} qty @ ₹{today_open:,.2f} (Open) | Net P&amp;L: {fmt_pnl(net_pnl, ret_pct)}"
            )

        mtm_open = sum(
            p["qty"] * float(stock_dfs[s].iloc[-1]["Open"])
            for s, p in state["positions"].items()
            if s in stock_dfs
        )
        liq_open_val = (state["liq_units"] * liq_open) if liq_open else state["liq_cost_basis"]
        morning_equity = state["cash"] + mtm_open + liq_open_val
        slot_budget = morning_equity / MAX_SLOTS
        min_trade_val = slot_budget * MIN_SLOT_FILL_PCT
        max_loss_rs = morning_equity * RISK_PCT

        for order in state.get("pending_buys", []):
            sym = order["symbol"]
            if len(state["positions"]) >= MAX_SLOTS:
                break
            if sym in state["positions"] or sym not in stock_dfs:
                continue

            today_open = float(stock_dfs[sym].iloc[-1]["Open"])
            prev_close = float(order["prev_close"])
            atr_stop = float(order["atr_stop"])

            if today_open > prev_close * (1.0 + MAX_GAP_UP_PCT) or today_open <= atr_stop:
                executed_today.append(
                    f"<span style='color:#f59e0b;'>SKIPPED BUY {sym.replace('.NS', '')}</span>: Open (₹{today_open:,.2f}) breached gap/ATR guard"
                )
                continue

            cur_liq_val = (state["liq_units"] * liq_open) if liq_open else 0.0
            total_liquid_pool = state["cash"] + cur_liq_val
            usable_cash = min(slot_budget, total_liquid_pool)
            risk_per_share = (today_open - atr_stop) + (VAR_CHARGE_RATE * today_open)
            if usable_cash < min_trade_val or risk_per_share <= 0 or max_loss_rs <= DP_CHARGE_PER_SELL:
                continue

            risk_qty = int((max_loss_rs - DP_CHARGE_PER_SELL) // risk_per_share)
            slot_qty = int(usable_cash // (today_open * (1.0 + VAR_CHARGE_RATE / 2.0)))
            qty = min(risk_qty, slot_qty)

            if qty >= 1 and (qty * today_open) >= min_trade_val:
                buy_val = qty * today_open
                buy_charge = buy_val * (VAR_CHARGE_RATE / 2.0)
                total_needed = buy_val + buy_charge

                if state["cash"] < total_needed and state["liq_units"] > 0 and liq_open:
                    shortfall = total_needed - state["cash"] + DP_CHARGE_PER_SELL + 5.0
                    u_sell = min(state["liq_units"], int(np.ceil(shortfall / liq_open)))
                    if u_sell > 0:
                        sell_proceeds = u_sell * liq_open
                        etf_sell_chg = sell_proceeds * (ETF_VAR_CHARGE_RATE / 2.0) + DP_CHARGE_PER_SELL
                        avg_cost = state["liq_cost_basis"] / state["liq_units"]
                        liq_pnl = (sell_proceeds - (u_sell * avg_cost)) - etf_sell_chg
                        state["liq_cost_basis"] -= u_sell * avg_cost
                        state["liq_units"] -= u_sell
                        state["cash"] += (sell_proceeds - etf_sell_chg)
                        state["realized_pnl"] += liq_pnl
                        state["total_charges"] += etf_sell_chg

                if state["cash"] >= total_needed:
                    state["cash"] -= total_needed
                    state["positions"][sym] = {
                        "signal_date": order["signal_date"],
                        "entry_date": latest_date_str,
                        "entry_price": round(today_open, 2),
                        "qty": qty,
                        "invested": round(buy_val, 2),
                        "buy_charge": round(buy_charge, 2),
                        "sma50_stop": order.get("sma50_stop", 0.0),
                        "sma200": order.get("sma200", 0.0)
                    }
                    executed_today.append(
                        f"<strong>BUY {sym.replace('.NS', '')}</strong>: {qty} qty @ ₹{today_open:,.2f} (Open) | Invested: ₹{buy_val:,.2f} | 3xATR Stop: ₹{atr_stop:,.2f}"
                    )

        if state["cash"] >= MIN_LIQUID_PARK_RS and liq_open and liq_open > 0:
            investable_liq = state["cash"] - 50.0
            new_units = int(investable_liq // (liq_open * (1.0 + ETF_VAR_CHARGE_RATE / 2.0)))
            if new_units >= 1:
                liq_buy_val = new_units * liq_open
                etf_buy_chg = liq_buy_val * (ETF_VAR_CHARGE_RATE / 2.0)
                state["cash"] -= (liq_buy_val + etf_buy_chg)
                state["liq_units"] += new_units
                state["liq_cost_basis"] += liq_buy_val
                state["total_charges"] += etf_buy_chg
                executed_today.append(
                    f"<strong>PARK LIQUIDCASE</strong>: {new_units} units @ ₹{liq_open:,.2f} (₹{liq_buy_val:,.2f})"
                )

        state["pending_sells"] = []
        state["pending_buys"] = []
        state["last_open_exec_date"] = latest_date_str

    current_ym = latest_market_dt.strftime("%Y-%m")
    next_bday_month = (latest_market_dt + pd.tseries.offsets.BDay(1)).strftime("%Y-%m")
    is_month_end_eod = (next_bday_month != current_ym)
    is_rebalance_eod = need_eod_scan and (
        is_empty_undeployed
        or (is_month_end_eod and state.get("last_rebalance_month") != next_bday_month)
    )

    scored_list = []
    if need_eod_scan:
        for sym, df_s in stock_dfs.items():
            if sym == LIQUID_TICKER or "Date_OK" not in df_s.columns:
                continue
            last = df_s.iloc[-1]
            if not bool(last["Date_OK"]) or np.isnan(last["Med_Turnover_Cr"]) or last["Med_Turnover_Cr"] < TURNOVER_FLOOR_CR:
                continue
            sc = score_sortino_r2(last)
            if sc is not None:
                scored_list.append((sc, sym, last))
        scored_list.sort(reverse=True, key=lambda x: x[0])

    keep_top8 = {sym for _, sym, _ in scored_list[:HOLD_RANK_CUTOFF]}

    pos_rows = []
    holdings_val = 0.0
    total_invested = 0.0
    tomorrow_sells = []

    for sym, pos in sorted(state["positions"].items()):
        if sym in stock_dfs:
            last = stock_dfs[sym].iloc[-1]
            cmp_price = float(last["Close"])
            sma50_stop = float(last["SMA_50"]) * 0.88 if "SMA_50" in last and not np.isnan(last["SMA_50"]) else pos.get("sma50_stop", 0.0)
            sma200_val = float(last["SMA_200"]) if "SMA_200" in last and not np.isnan(last["SMA_200"]) else pos.get("sma200", 0.0)
            pos["sma50_stop"] = round(sma50_stop, 2)
            pos["sma200"] = round(sma200_val, 2)
        else:
            cmp_price = pos["entry_price"]
            sma50_stop = pos.get("sma50_stop", 0.0)
            sma200_val = pos.get("sma200", 0.0)

        cur_val = pos["qty"] * cmp_price
        unr_pnl = cur_val - pos["invested"]
        unr_pct = (unr_pnl / pos["invested"]) * 100.0

        holdings_val += cur_val
        total_invested += pos["invested"]
        pos["cmp"] = round(cmp_price, 2)
        pos["pnl"] = round(unr_pnl, 2)
        pos["pnl_pct"] = round(unr_pct, 2)
        pos["buffer_pct"] = round(((cmp_price - sma50_stop) / cmp_price) * 100.0, 2) if (sma50_stop > 0 and cmp_price > 0) else 0.0

        pos_rows.append({
            "symbol": sym.replace(".NS", ""),
            "entry": pos["entry_price"],
            "cmp": cmp_price,
            "qty": pos["qty"],
            "sma50_stop": sma50_stop,
            "sma200": sma200_val,
            "unr_pnl": unr_pnl,
            "unr_pct": unr_pct
        })

        if need_eod_scan and sym in stock_dfs and "SMA_200" in stock_dfs[sym].columns:
            hit_200 = (sma200_val > 0) and (cmp_price < sma200_val)
            hit_12pct = (sma50_stop > 0) and (cmp_price < sma50_stop)
            hit_rank = is_rebalance_eod and (sym not in keep_top8)
            if hit_200:
                tomorrow_sells.append({"symbol": sym, "reason": "SMA200_Break"})
            elif hit_12pct:
                tomorrow_sells.append({"symbol": sym, "reason": "SMA50_12Pct_Stop"})
            elif hit_rank:
                tomorrow_sells.append({"symbol": sym, "reason": "Rank_Drop"})

    tomorrow_buys = []
    if need_eod_scan:
        if is_rebalance_eod:
            for sc, sym, last in scored_list:
                if sym in state["positions"] or np.isnan(last["ATR_14"]):
                    continue
                tomorrow_buys.append({
                    "symbol": sym,
                    "signal_date": latest_date_str,
                    "prev_close": round(float(last["Close"]), 2),
                    "atr_stop": round(float(last["Close"]) - 3.0 * float(last["ATR_14"]), 2),
                    "sma50_stop": round(float(last["SMA_50"]) * 0.88, 2) if not np.isnan(last["SMA_50"]) else 0.0,
                    "sma200": round(float(last["SMA_200"]), 2) if not np.isnan(last["SMA_200"]) else 0.0,
                    "score": round(float(sc), 4)
                })
        state["pending_sells"] = tomorrow_sells
        state["pending_buys"] = tomorrow_buys
        state["last_eod_scan_date"] = latest_date_str
        if is_rebalance_eod:
            state["last_rebalance_month"] = next_bday_month
    elif not is_intraday:
        tomorrow_sells = state.get("pending_sells", [])
        tomorrow_buys = state.get("pending_buys", [])
        is_rebalance_eod = len(tomorrow_buys) > 0

    liq_val = (state["liq_units"] * liq_close) if liq_close else state["liq_cost_basis"]
    total_equity = state["cash"] + holdings_val + liq_val
    unrealized_pnl = holdings_val - total_invested
    total_ret_pct = ((total_equity - state["initial_capital"]) / state["initial_capital"]) * 100.0
    nifty_ret_pct = ((latest_nifty_close - state["nifty_start_close"]) / state["nifty_start_close"]) * 100.0
    nifty_eq = state["initial_capital"] * (latest_nifty_close / state["nifty_start_close"])

    if not is_intraday:
        state["last_processed_date"] = latest_date_str
        eq_entry = {
            "date": latest_date_str,
            "equity": round(total_equity, 2),
            "cash": round(state["cash"], 2),
            "liq_val": round(liq_val, 2),
            "nifty_eq": round(nifty_eq, 2),
            "open_slots": len(state["positions"])
        }
        state["equity_history"] = [e for e in state["equity_history"] if e.get("date") != latest_date_str]
        state["equity_history"].append(eq_entry)

    save_state(state)

    short_date = latest_market_dt.strftime("%d %b")
    mode_label = f"LIVE {ist_now.strftime('%H:%M')} IST" if is_intraday else f"FINAL EOD ({latest_date_str})"
    subject = f"FIP SC100 Trader - ₹{total_equity:,.2f} ({short_date}{' Live' if is_intraday else ' EOD'})"
    overview = {
        "total_equity": total_equity,
        "cash": state["cash"],
        "liq_val": liq_val,
        "liq_units": state["liq_units"],
        "unrealized_pnl": unrealized_pnl,
        "realized_pnl": state["realized_pnl"],
        "total_ret_pct": total_ret_pct,
        "nifty_ret_pct": nifty_ret_pct
    }
    html_body = build_email_html(
        mode_label, overview, pos_rows, executed_today, tomorrow_sells, tomorrow_buys, len(state["positions"]), is_intraday, is_rebalance_eod
    )
    send_email(subject, html_body)


if __name__ == "__main__":
    run()            
