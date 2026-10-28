import datetime
import json
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import numpy as np
import pandas as pd
import yfinance as yf

# CONFIGURATION
STATE_FILE = "sandbox_state.json"
CSV_FILE = "ind_niftysmallcap100list.csv"


def load_state():
  if os.path.exists(STATE_FILE):
    with open(STATE_FILE, "r") as f:
      return json.load(f)
  return {
      "cash": 2000.0,
      "last_deposit_month": "",
      "active_trades": [],
      "completed_trades": [],
  }


def save_state(state):
  with open(STATE_FILE, "w") as f:
    json.dump(state, f, indent=4)


def calculate_indicators(df):
  # Drop multi-index columns if returned by yfinance
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)

  # ADX (14)
  df["H-L"] = df["High"] - df["Low"]
  df["H-PC"] = abs(df["High"] - df["Close"].shift(1))
  df["L-NC"] = abs(df["Low"] - df["Close"].shift(1))
  df["TR"] = df[["H-L", "H-PC", "L-NC"]].max(axis=1)

  df["UPMOVE"] = df["High"] - df["High"].shift(1)
  df["DOWNMOVE"] = df["Low"].shift(1) - df["Low"]

  df["+DM"] = np.where(
      (df["UPMOVE"] > df["DOWNMOVE"]) & (df["UPMOVE"] > 0), df["UPMOVE"], 0.0
  )
  df["-DM"] = np.where(
      (df["DOWNMOVE"] > df["UPMOVE"]) & (df["DOWNMOVE"] > 0),
      df["DOWNMOVE"],
      0.0,
  )

  df["TR14"] = df["TR"].rolling(14).sum()
  df["+DI14"] = 100 * (df["+DM"].rolling(14).sum() / df["TR14"])
  df["-DI14"] = 100 * (df["-DM"].rolling(14).sum() / df["TR14"])
  df["DX"] = (
      100
      * abs(df["+DI14"] - df["-DI14"])
      / (df["+DI14"] + df["+DI14"]).replace(0, 1)
  )
  df["ADX"] = df["DX"].rolling(14).mean()

  # Supertrend (10, 3)
  period, multiplier = 10, 3
  hl2 = (df["High"] + df["Low"]) / 2
  atr = df["TR"].rolling(period).mean()
  upperband = hl2 + (multiplier * atr)
  lowerband = hl2 - (multiplier * atr)

  st = pd.Series(0.0, index=df.index)
  st_direction = pd.Series(1, index=df.index)

  for i in range(period, len(df)):
    if df["Close"].iloc[i] > upperband.iloc[i - 1]:
      st_direction.iloc[i] = 1
    elif df["Close"].iloc[i] < lowerband.iloc[i - 1]:
      st_direction.iloc[i] = -1
    else:
      st_direction.iloc[i] = st_direction.iloc[i - 1]
      if (
          st_direction.iloc[i] == 1
          and lowerband.iloc[i] < lowerband.iloc[i - 1]
      ):
        lowerband.iloc[i] = lowerband.iloc[i - 1]
      if (
          st_direction.iloc[i] == -1
          and upperband.iloc[i] > upperband.iloc[i - 1]
      ):
        upperband.iloc[i] = upperband.iloc[i - 1]
    st.iloc[i] = (
        lowerband.iloc[i] if st_direction.iloc[i] == 1 else upperband.iloc[i]
    )

  df["Supertrend"] = st
  df["ST_Direction"] = st_direction
  return df


def run_daily_bot():
  state = load_state()

  # Monthly deposit logic: Add ₹2,000 on or after the 5th of the month (once per month)
  today = datetime.date.today()
  today_str = today.strftime("%Y-%m-%d")
  current_month_key = today.strftime("%Y-%m")

  if "last_deposit_month" not in state:
    state["last_deposit_month"] = ""

  deposit_added = False
  if today.day >= 5 and state["last_deposit_month"] != current_month_key:
    state["cash"] += 2000.0
    state["last_deposit_month"] = current_month_key
    deposit_added = True

  uploaded_df = pd.read_csv(CSV_FILE)
  tickers = [str(sym).strip() + ".NS" for sym in uploaded_df["Symbol"].tolist()]

  report_lines = [
      f"🤖 Small-Cap Sandbox Daily Paper Trade Report - {today_str}\n",
  ]
  if deposit_added:
    report_lines.append(
        "💰 Monthly Tuition Deposit Added: +₹2,000.00 to Cash Balance\n"
    )

  # 1. Check exits for active trades
  still_active = []
  for trade in state["active_trades"]:
    ticker = trade["ticker"]
    try:
      df = yf.download(ticker, period="10d", progress=False, auto_adjust=True)
      if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
      df = calculate_indicators(df)

      latest = df.iloc[-1]
      current_close = latest["Close"]
      trade["current_val"] = trade["shares"] * current_close
      pnl_pct = (
          (current_close - trade["entry_price"]) / trade["entry_price"]
      ) * 100

      # Exit condition: Supertrend Red close (-1)
      if latest["ST_Direction"] == -1:
        exit_price = current_close * 0.995  # 0.5% slippage buffer
        gross_exit = trade["shares"] * exit_price
        net_pnl = gross_exit - trade["net_invested"]
        net_return = (net_pnl / trade["net_invested"]) * 100

        state["cash"] += gross_exit
        state["completed_trades"].append({
            "ticker": ticker,
            "entry_date": trade["entry_date"],
            "exit_date": today_str,
            "net_pnl": round(net_pnl, 2),
            "return_pct": round(net_return, 2),
        })
        report_lines.append(
            f"🔴 EXITED {ticker} at ₹{exit_price:.2f} | PnL:"
            f" {net_return:+.2f}% (₹{net_pnl:+,.2f})"
        )
      else:
        still_active.append(trade)
        report_lines.append(
            f"🟢 HOLDING {ticker} | Price: ₹{current_close:.2f} | PnL:"
            f" {pnl_pct:+.2f}%"
        )
    except Exception as e:
      still_active.append(trade)
      report_lines.append(
          f"⚠️ Error checking active trade {ticker}: {str(e)}"
      )

  state["active_trades"] = still_active

  # 2. Calculate Total Portfolio Capital & Slots
  total_active_val = sum(t["current_val"] for t in state["active_trades"])
  total_capital = state["cash"] + total_active_val

  if total_capital < 5000:
    max_slots = 1
  elif total_capital < 6000:
    max_slots = 2
  elif total_capital < 8000:
    max_slots = 3
  elif total_capital < 10000:
    max_slots = 4
  else:
    max_slots = 5

  # 3. Scan universe for new triggers (ADX > 25 & Supertrend Green Flip)
  triggers = []
  if len(state["active_trades"]) < max_slots:
    for ticker in tickers:
      if any(t["ticker"] == ticker for t in state["active_trades"]):
        continue
      try:
        df = yf.download(ticker, period="30d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
          df.columns = df.columns.droplevel(1)
        df = calculate_indicators(df)
        if len(df) >= 2:
          prev_dir = df["ST_Direction"].iloc[-2]
          curr_dir = df["ST_Direction"].iloc[-1]
          adx_val = df["ADX"].iloc[-1]

          if prev_dir == -1 and curr_dir == 1 and adx_val > 25:
            triggers.append((adx_val, ticker, df.iloc[-1]["Open"]))
      except Exception:
        pass

    # Rank by highest ADX strength
    triggers.sort(key=lambda x: x[0], reverse=True)

    for adx_val, ticker, open_px in triggers:
      if len(state["active_trades"]) >= max_slots:
        break
      if state["cash"] < 500:
        break

      entry_price = open_px * 1.005  # 0.5% slippage buffer
      slot_budget = min(total_capital * 0.20, state["cash"])

      # Whole integer shares (Indian market rule: no fractional shares)
      shares = int(slot_budget / entry_price)
      if shares < 1:
        continue  # Skip if budget cannot afford at least 1 full share

      actual_cost = shares * entry_price
      state["cash"] -= actual_cost
      state["active_trades"].append({
          "ticker": ticker,
          "shares": shares,
          "entry_price": round(entry_price, 2),
          "net_invested": round(actual_cost, 2),
          "current_val": round(actual_cost, 2),
          "entry_date": today_str,
      })
      report_lines.append(
          f"🚀 ENTERED {ticker} ({shares} shares) at ₹{entry_price:.2f} (ADX:"
          f" {adx_val:.1f}) | Invested: ₹{actual_cost:,.2f}"
      )

  report_lines.append(
      f"\n--- Portfolio Summary ---\nCash: ₹{state['cash']:,.2f}\nActive"
      f" Holdings: ₹{total_active_val:,.2f}\nTotal Portfolio Value:"
      f" ₹{total_capital:,.2f}\nOpen Slots: {len(state['active_trades'])} /"
      f" {max_slots}"
  )

  report_body = "\n".join(report_lines)
  print(report_body)
  save_state(state)
  send_email_report(report_body)


def send_email_report(body):
  sender_email = os.environ.get("EMAIL_USER")
  sender_password = os.environ.get("EMAIL_PASS")
  recipient_email = os.environ.get("EMAIL_RECEIVERS")

  if not sender_email or not sender_password or not recipient_email:
    print("Email secrets (EMAIL_USER, EMAIL_PASS, EMAIL_RECEIVERS) not found.")
    return

  msg = MIMEMultipart()
  msg["From"] = sender_email
  msg["To"] = recipient_email
  msg["Subject"] = (
      f"📈 Small-Cap Sandbox Paper Trade Report - {datetime.date.today()}"
  )
  msg.attach(MIMEText(body, "plain"))

  try:
    server = smtplib.SMTP("smtp.gmail.com", 587)
    server.starttls()
    server.login(sender_email, sender_password)
    recipients = [r.strip() for r in recipient_email.split(",")]
    server.sendmail(sender_email, recipients, msg.as_string())
    server.quit()
    print("Daily report email sent successfully!")
  except Exception as e:
    print(f"Failed to send email: {e}")


if __name__ == "__main__":
  run_daily_bot()
