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
# 1. LOCKED STRATEGY PARAMETERS (v2.4 — 5 SLOTS + DIRECT NSE FEED)
# ==========================================
INITIAL_CAPITAL = 50000.0
MAX_SLOTS = 5
MIN_SLOT_FILL_PCT = 0.25        # Min trade = 25% of a slot (₹2,500 initially)
RISK_PCT = 0.05                 # 5% max loss per trade (incl. charges)
RISK_MODE = "PORTFOLIO"         # "PORTFOLIO" = 5% of Total Equity, capped by slot budget

ST_PERIOD = 10
ST_MULTIPLIER = 3.0
ADX_PERIOD = 14
ADX_MIN = 15.0
ADX_MAX = 30.0
MAX_GAP_UP_PCT = 0.03           # Skip if morning open gaps up > 3%

# NSE Equity Delivery Charges (Zero-Brokerage)
VAR_CHARGE_RATE = 0.00223       # ~0.223% round-trip
DP_CHARGE_PER_SELL = 15.34      # ₹13 + 18% GST per sell

STATE_FILE = "state.json"
TRADES_CSV = "trades.csv"
CONSTITUENTS_CSV = "constituents.csv"


# ==========================================
# 2. STATE PERSISTENCE HELPERS
# ==========================================
def load_state():
    if not os.path.exists(TRADES_CSV):
        pd.DataFrame(columns=[
            "Symbol", "Signal_Date", "Entry_Date", "Exit_Date", "Cal_Days",
            "Qty", "Entry_Price", "Exit_Price", "Invested", "Charges",
            "Net_PnL", "Return_Pct", "Outcome"
        ]).to_csv(TRADES_CSV, index=False)

    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            st = json.load(f)
            st.setdefault("last_open_exec_date", st.get("last_processed_date"))
            st.setdefault("last_eod_scan_date", st.get("last_processed_date"))
            st.setdefault("last_nifty_close", st.get("nifty_start_close"))
            return st
    return {
        "initial_capital": INITIAL_CAPITAL,
        "cash": INITIAL_CAPITAL,
        "realized_pnl": 0.0,
        "total_charges": 0.0,
        "last_open_exec_date": None,
        "last_eod_scan_date": None,
        "last_processed_date": None,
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
# 3. FETCH NIFTY SMALLCAP 100 CONSTITUENTS & NIFTY FALLBACK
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
        symbols = sorted([f"{s.strip()}.NS" for s in df_list["Symbol"].dropna().unique()])
        if len(symbols) >= 80:
            pd.DataFrame({"Symbol": symbols}).to_csv(CONSTITUENTS_CSV, index=False)
            return symbols
    except Exception as e:
        print(f"NSE live fetch skipped ({e}); falling back to cached CSV.")

    if os.path.exists(CONSTITUENTS_CSV):
        return pd.read_csv(CONSTITUENTS_CSV)["Symbol"].dropna().tolist()

    fallback = [
        "ANGELONE", "CDSL", "MCX", "IIFL", "RBLBANK", "IDBI", "POONAWALLA", "PNBHOUSING",
        "KARURVYSYA", "MANAPPURAM", "CAMS", "KFINTECH", "FIVESTAR", "WELCORP", "SONACOMS",
        "GLAND", "NAVINFLUOR", "LAURUSLABS", "NATCOPHARM", "PPLPHARMA", "NH", "LALPATHLAB",
        "ASTERDM", "MEDANTA", "RADICO", "DEVYANI", "JUBLFOOD", "WESTLIFE", "PVRINOX",
        "BRIGADE", "SOBHA", "ANANTRAJ", "CESC", "RPOWER", "INOXWIND", "SUZLON",
        "GRSE", "DATAPATTNS", "BEML", "KEC", "KPIL", "RITES", "RAILTEL", "IRCON",
        "HINDCOPPER", "NATIONALUM", "NMDC", "GESHIP", "AEGISLOG", "GSPL", "MGL", "IGL",
        "MRPL", "CASTROLIND", "CHAMBLFERT", "AARTIIND", "HSCL", "PCBL", "DEEPAKNTR",
        "AFFLE", "KPITTECH", "NEWGEN", "BSOFT", "FSL", "REDINGTON", "AMBER", "PGEL",
        "BLUESTARCO", "CROMPTON", "WHIRLPOOL", "BATAINDIA", "CENTURYPLY", "KAJARIACER",
        "JBMA", "RKFORGE", "EXIDEIND", "ARE&M", "APOLLOTYRE", "CEATLTD", "FORCEMOT",
        "ACE", "JWL", "TITAGARH", "FINCABLES", "HFCL", "ITI", "TEJASNET", "TRITURBINE",
        "APARINDS", "ELGIEQUIP", "KAYNES", "SYRMA", "NUVAMA", "360ONE", "MOTILALOFS"
    ]
    symbols = [f"{s}.NS" for s in fallback]
    pd.DataFrame({"Symbol": symbols}).to_csv(CONSTITUENTS_CSV, index=False)
    return symbols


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


# ==========================================
# 4. WILDER ADX (14) & SUPERTREND (10, 3)
# ==========================================
def compute_indicators(df, st_period=10, st_mult=3.0, adx_period=14):
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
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

    atr_st = wilder_rma(tr, st_period)
    hl2 = (high + low) / 2.0
    basic_ub = hl2 + st_mult * atr_st
    basic_lb = hl2 - st_mult * atr_st

    final_ub = np.copy(basic_ub)
    final_lb = np.copy(basic_lb)
    st_line = np.full(n, np.nan)
    st_dir = np.ones(n, dtype=int)

    for i in range(st_period, n):
        if i == st_period:
            st_dir[i] = 1 if close[i] > basic_ub[i] else -1
            st_line[i] = final_lb[i] if st_dir[i] == 1 else final_ub[i]
            continue

        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]) else final_lb[i - 1]

        if st_dir[i - 1] == 1:
            if close[i] < final_lb[i]:
                st_dir[i], st_line[i] = -1, final_ub[i]
            else:
                st_dir[i], st_line[i] = 1, final_lb[i]
        else:
            if close[i] > final_ub[i]:
                st_dir[i], st_line[i] = 1, final_lb[i]
            else:
                st_dir[i], st_line[i] = -1, final_ub[i]

    up_move = np.zeros(n)
    down_move = np.zeros(n)
    for i in range(1, n):
        up_move[i] = high[i] - high[i - 1]
        down_move[i] = low[i - 1] - low[i]

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr_adx = wilder_rma(tr, adx_period)
    plus_di = 100.0 * wilder_rma(plus_dm, adx_period) / atr_adx
    minus_di = 100.0 * wilder_rma(minus_dm, adx_period) / atr_adx
    denom = plus_di + minus_di
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where(denom == 0, np.nan, denom)

    adx = np.full(n, np.nan)
    first_adx_idx = 2 * adx_period - 1
    if n > first_adx_idx:
        adx[first_adx_idx] = np.nanmean(dx[adx_period:first_adx_idx + 1])
        for i in range(first_adx_idx + 1, n):
            adx[i] = ((adx[i - 1] * (adx_period - 1)) + dx[i]) / adx_period

    out = df.copy()
    out["ST_Line"] = st_line
    out["ST_Dir"] = st_dir
    out["ST_Dir_Prev"] = out["ST_Dir"].shift(1)
    out["Plus_DI"] = plus_di
    out["Minus_DI"] = minus_di
    out["ADX"] = adx
    out["ADX_Prev"] = out["ADX"].shift(1)
    return out


# ==========================================
# 5. HTML EMAIL REPORT BUILDER
# ==========================================
def fmt_pnl(val, pct=None):
    color = "#22c55e" if val >= 0 else "#ef4444"
    pct_str = f" ({pct:+.2f}%)" if pct is not None else ""
    return f'<span style="color:{color}; font-weight:600;">₹{val:,.2f}{pct_str}</span>'


def build_email_html(mode_label, overview, pos_rows, executed_today, tomorrow_sells, tomorrow_buys, active_slots, is_intraday):
    if pos_rows:
        rows_html = ""
        for r in pos_rows:
            rows_html += f"""
            <tr style="border-bottom: 1px solid #334155;">
                <td style="padding: 8px 6px; font-weight: 700;">{r['symbol']}</td>
                <td style="padding: 8px 6px;">₹{r['entry']:,.2f}</td>
                <td style="padding: 8px 6px;">₹{r['cmp']:,.2f}</td>
                <td style="padding: 8px 6px;">{r['qty']}</td>
                <td style="padding: 8px 6px;">₹{r['invested']:,.2f}</td>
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
                    <th style="padding:8px 6px;">Invested</th>
                    <th style="padding:8px 6px;">Unrealized P&amp;L</th>
                </tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        """
    else:
        positions_section = '<p style="color:#94a3b8; font-size:14px;">No active positions.</p>'

    if executed_today:
        exec_items = "".join(f"<li style='margin-bottom:4px;'>{line}</li>" for line in executed_today)
        executed_section = f"<ul style='padding-left:20px; font-size:14px;'>{exec_items}</ul>"
    else:
        executed_section = '<p style="font-size:14px;">No new trades executed on this run.</p>'

    if is_intraday:
        action_plan_html = """
        <p style="font-size:14px; color:#94a3b8; margin:6px 0;">
            <em>Market Open — Direct NSE Live CMP Refresh:</em> Portfolio values updated with live NSE prices. Final EOD close &amp; next-day signals will lock after market close (3:35 PM IST).
        </p>
        """
    else:
        sell_str = (
            f'<span style="color:#ef4444; font-weight:600;">{", ".join(s.replace(".NS", "") for s in tomorrow_sells)}</span>'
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
            buy_str = "None"

        action_plan_html = f"""
        <p style="font-size:14px; margin:6px 0;"><strong>SELL ORDERS:</strong> {sell_str}</p>
        <p style="font-size:14px; margin:6px 0;"><strong>BUY ORDERS:</strong> {buy_str}</p>
        """

    return f"""
    <html>
    <body style="margin:0; padding:16px; background-color:#0f172a; font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif; color:#f1f5f9;">
        <div style="max-width:640px; margin:0 auto; background-color:#1e293b; border-radius:10px; padding:20px; border:1px solid #334155;">
            <h2 style="margin-top:0; font-size:20px; color:#f8fafc;">Daily Portfolio Overview <span style="font-size:12px; color:#38bdf8;">[{mode_label}]</span></h2>
            <ul style="font-size:14px; line-height:1.7; padding-left:20px; margin-bottom:20px;">
                <li><strong>Total Equity:</strong> ₹{overview['total_equity']:,.2f} ({overview['total_ret_pct']:+.2f}% vs. Nifty {overview['nifty_ret_pct']:+.2f}%)</li>
                <li><strong>Liquid Cash:</strong> ₹{overview['cash']:,.2f}</li>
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
    print(f"Report emailed to {recipients}")


# ==========================================
# 6. MAIN DAILY PAPER-TRADING ENGINE (DIRECT NSE + IDEMPOTENT)
# ==========================================
def run():
    state = load_state()

    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    today_ist_str = ist_now.strftime("%Y-%m-%d")
    ist_mins = ist_now.hour * 60 + ist_now.minute
    is_weekday = ist_now.weekday() < 5

    # 1. Try Direct NSE Feed First (Live API + Official UDiFF EOD Bhavcopy)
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
    print(f"Session Date: {latest_date_str} | Source: {feed_src} | NSE Quotes Loaded: {len(nse_quotes)}")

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

    need_morning_exec = (state.get("last_open_exec_date") != latest_date_str)
    need_eod_scan = (not is_intraday) and (state.get("last_eod_scan_date") != latest_date_str)

    if need_eod_scan:
        tickers = get_constituents()
        all_symbols = sorted(list(set(tickers + list(state["positions"].keys()))))
        dl_period = "6mo"
    else:
        queued_syms = list(state.get("pending_sells", [])) + [b["symbol"] for b in state.get("pending_buys", [])]
        all_symbols = sorted(list(set(list(state["positions"].keys()) + queued_syms)))
        dl_period = "5d"

    stock_dfs = {}
    if all_symbols:
        raw = yf.download(all_symbols, period=dl_period, group_by="ticker", auto_adjust=False, progress=False, threads=True)
        for sym in all_symbols:
            try:
                df_s = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
                df_s = df_s.dropna(subset=["Open", "High", "Low", "Close"])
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
                    if need_eod_scan and len(df_s) > 40:
                        stock_dfs[sym] = compute_indicators(df_s, ST_PERIOD, ST_MULTIPLIER, ADX_PERIOD)
                    else:
                        stock_dfs[sym] = df_s
            except Exception:
                continue

    executed_today = []

    if need_morning_exec:
        for sym in state.get("pending_sells", []):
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
                "Outcome": "WIN" if net_pnl > 0 else "LOSS"
            })

            executed_today.append(
                f"<strong>SELL {sym.replace('.NS', '')}</strong>: {qty} qty @ ₹{today_open:,.2f} (Open) | Net P&amp;L: {fmt_pnl(net_pnl, ret_pct)}"
            )

        mtm_open = sum(
            p["qty"] * float(stock_dfs[s].iloc[-1]["Open"])
            for s, p in state["positions"].items()
            if s in stock_dfs
        )
        morning_equity = state["cash"] + mtm_open
        slot_budget = morning_equity / MAX_SLOTS
        min_trade_val = slot_budget * MIN_SLOT_FILL_PCT
        max_loss_rs = (morning_equity * RISK_PCT) if RISK_MODE == "PORTFOLIO" else (slot_budget * RISK_PCT)

        for order in state.get("pending_buys", []):
            sym = order["symbol"]
            if len(state["positions"]) >= MAX_SLOTS:
                break
            if sym in state["positions"] or sym not in stock_dfs:
                continue

            today_open = float(stock_dfs[sym].iloc[-1]["Open"])
            prev_close = float(order["prev_close"])
            st_stop = float(order["st_stop"])

            if today_open > prev_close * (1.0 + MAX_GAP_UP_PCT):
                executed_today.append(
                    f"<span style='color:#f59e0b;'>SKIPPED BUY {sym.replace('.NS', '')}</span>: Gapped up > 3% at open (₹{today_open:,.2f})"
                )
                continue

            usable_cash = min(slot_budget, state["cash"])
            risk_per_share = (today_open - st_stop) + (VAR_CHARGE_RATE * today_open)
            if usable_cash < min_trade_val or risk_per_share <= 0 or max_loss_rs <= DP_CHARGE_PER_SELL:
                continue

            risk_qty = int((max_loss_rs - DP_CHARGE_PER_SELL) // risk_per_share)
            slot_qty = int(usable_cash // (today_open * (1.0 + VAR_CHARGE_RATE / 2.0)))
            qty = min(risk_qty, slot_qty)

            if qty >= 1 and (qty * today_open) >= min_trade_val:
                buy_val = qty * today_open
                buy_charge = buy_val * (VAR_CHARGE_RATE / 2.0)
                state["cash"] -= (buy_val + buy_charge)
                state["positions"][sym] = {
                    "signal_date": order["signal_date"],
                    "entry_date": latest_date_str,
                    "entry_price": round(today_open, 2),
                    "qty": qty,
                    "invested": round(buy_val, 2),
                    "buy_charge": round(buy_charge, 2)
                }
                executed_today.append(
                    f"<strong>BUY {sym.replace('.NS', '')}</strong>: {qty} qty @ ₹{today_open:,.2f} (Open) | Invested: ₹{buy_val:,.2f} | ST Stop: ₹{st_stop:,.2f}"
                )
            else:
                executed_today.append(
                    f"<span style='color:#f59e0b;'>SKIPPED BUY {sym.replace('.NS', '')}</span>: Share price (₹{today_open:,.2f}) exceeds slot budget (₹{slot_budget:,.2f})"
                )

        state["pending_sells"] = []
        state["pending_buys"] = []
        state["last_open_exec_date"] = latest_date_str

    pos_rows = []
    holdings_val = 0.0
    total_invested = 0.0
    tomorrow_sells = []

    for sym, pos in sorted(state["positions"].items()):
        cmp_price = float(stock_dfs[sym].iloc[-1]["Close"]) if sym in stock_dfs else pos["entry_price"]
        cur_val = pos["qty"] * cmp_price
        unr_pnl = cur_val - pos["invested"]
        unr_pct = (unr_pnl / pos["invested"]) * 100.0

        # ---> ADD THIS FOR SUPERTREND STOP LOSS & DASHBOARD <---
        if sym in stock_dfs and "ST_Line" in stock_dfs[sym].columns and not np.isnan(stock_dfs[sym].iloc[-1]["ST_Line"]):
            st_stop_val = float(stock_dfs[sym].iloc[-1]["ST_Line"])
        else:
            st_stop_val = float(pos.get("stop_loss", 0.0))

        pos["cmp"] = round(cmp_price, 2)
        pos["pnl"] = round(unr_pnl, 2)
        pos["pnl_pct"] = round(unr_pct, 2)
        pos["stop_loss"] = round(st_stop_val, 2)
        pos["buffer_pct"] = round(((cmp_price - st_stop_val) / cmp_price) * 100.0, 2) if (st_stop_val > 0 and cmp_price > 0) else 0.0

        holdings_val += cur_val
        total_invested += pos["invested"]

        pos_rows.append({
            "symbol": sym.replace(".NS", ""),
            "entry": pos["entry_price"],
            "cmp": cmp_price,
            "qty": pos["qty"],
            "invested": pos["invested"],
            "unr_pnl": unr_pnl,
            "unr_pct": unr_pct
        })

        if need_eod_scan and sym in stock_dfs and "ST_Dir" in stock_dfs[sym].columns:
            if int(stock_dfs[sym].iloc[-1]["ST_Dir"]) == -1:
                tomorrow_sells.append(sym)

    tomorrow_buys = []
    if need_eod_scan:
        for sym, df_s in stock_dfs.items():
            if sym in state["positions"] or "ST_Dir" not in df_s.columns:
                continue
            last = df_s.iloc[-1]
            if np.isnan(last["ADX"]) or np.isnan(last["ADX_Prev"]) or np.isnan(last["ST_Line"]):
                continue

            st_flip = (int(last["ST_Dir"]) == 1) and (int(last["ST_Dir_Prev"]) == -1)
            adx_ok = (ADX_MIN <= last["ADX"] <= ADX_MAX) and (last["ADX"] > last["ADX_Prev"])
            di_ok = last["Plus_DI"] > last["Minus_DI"]

            if st_flip and adx_ok and di_ok:
                tomorrow_buys.append({
                    "symbol": sym,
                    "signal_date": latest_date_str,
                    "prev_close": round(float(last["Close"]), 2),
                    "st_stop": round(float(last["ST_Line"]), 2),
                    "adx_slope": round(float(last["ADX"] - last["ADX_Prev"]), 4)
                })
        tomorrow_buys.sort(reverse=True, key=lambda x: x["adx_slope"])

        state["pending_sells"] = tomorrow_sells
        state["pending_buys"] = tomorrow_buys
        state["last_eod_scan_date"] = latest_date_str
    elif not is_intraday:
        tomorrow_sells = state.get("pending_sells", [])
        tomorrow_buys = state.get("pending_buys", [])

    total_equity = state["cash"] + holdings_val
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
            "nifty_eq": round(nifty_eq, 2),
            "open_slots": len(state["positions"])
        }
        state["equity_history"] = [e for e in state["equity_history"] if e.get("date") != latest_date_str]
        state["equity_history"].append(eq_entry)

    save_state(state)

    short_date = latest_market_dt.strftime("%d %b")
    mode_label = f"LIVE {ist_now.strftime('%H:%M')} IST" if is_intraday else f"FINAL EOD ({latest_date_str})"
    subject = f"Algo Trader - ₹{total_equity:,.2f} ({short_date}{' Live' if is_intraday else ' EOD'})"
    overview = {
        "total_equity": total_equity,
        "cash": state["cash"],
        "unrealized_pnl": unrealized_pnl,
        "realized_pnl": state["realized_pnl"],
        "total_ret_pct": total_ret_pct,
        "nifty_ret_pct": nifty_ret_pct
    }
    html_body = build_email_html(
        mode_label, overview, pos_rows, executed_today, tomorrow_sells, tomorrow_buys, len(state["positions"]), is_intraday
    )
    send_email(subject, html_body)


if __name__ == "__main__":
    run()
