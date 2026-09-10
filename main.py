import os, json, smtplib, urllib.request, warnings
from datetime import datetime, date
import yfinance as yf
import pandas as pd
import pandas_ta as ta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

warnings.filterwarnings('ignore')

STATE_FILE = "portfolio_state.json"
MAX_SLOTS = 5
INITIAL_CAPITAL = 50000.0
LIQUID_DAILY_RATE = 0.065 / 365  # ~6.5% annual yield

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return {
        "liquid_cash": INITIAL_CAPITAL,
        "positions": [],
        "pending_buys": [],
        "pending_sells": [],
        "history": [],
        "last_run_date": None
    }

def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)

def run_engine():
    state = load_state()
    today_str = str(date.today())
    
    if state["last_run_date"] == today_str:
        print("Engine already ran today.")
        return None
        
    print(f"Starting T+1 Engine for {today_str}...")
    
    # 1. Accrue Liquid Fund Interest
    state["liquid_cash"] *= (1 + LIQUID_DAILY_RATE)
    
    # Fetch NSE 500 Tickers
    url = 'https://archives.nseindia.com/content/indices/ind_nifty500list.csv'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as response:
            tickers = (pd.read_csv(response)['Symbol'] + '.NS').tolist()
    except:
        tickers = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ITC.NS']

    executed_today = []
    total_realized_equity = state["liquid_cash"] + sum([p['invested'] for p in state["positions"]])
    
    # 2. Execute Pending Sells (At Today's Open)
    remaining_positions = []
    for pos in state["positions"]:
        if pos['ticker'] in state["pending_sells"]:
            try:
                df = yf.download(pos['ticker'], period="5d", interval="1d", progress=False)
                if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
                sell_price = float(df.iloc[-1]['Open'])
                
                revenue = pos['shares'] * sell_price
                profit = revenue - pos['invested']
                state["liquid_cash"] += revenue
                
                executed_today.append(f"SOLD {pos['ticker']} @ ₹{sell_price:.2f} | PnL: ₹{profit:.2f}")
                state["history"].append({"ticker": pos['ticker'], "profit": profit, "date": today_str})
            except:
                remaining_positions.append(pos)
        else:
            remaining_positions.append(pos)
    state["positions"] = remaining_positions
    state["pending_sells"] = []

    # 3. Execute Pending Buys (At Today's Open)
    for ticker in state["pending_buys"]:
        if len(state["positions"]) >= MAX_SLOTS:
            executed_today.append(f"SKIPPED {ticker} (Max 5 slots full)")
            continue
            
        slot_size = total_realized_equity / MAX_SLOTS
        allocation = min(slot_size, state["liquid_cash"])
        
        try:
            df = yf.download(ticker, period="5d", interval="1d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
            buy_price = float(df.iloc[-1]['Open'])
            
            if allocation >= buy_price:
                shares = int(allocation // buy_price)
                invested = shares * buy_price
                state["liquid_cash"] -= invested
                
                state["positions"].append({
                    "ticker": ticker,
                    "buy_price": buy_price,
                    "shares": shares,
                    "invested": invested,
                    "buy_date": today_str
                })
                executed_today.append(f"BOUGHT {ticker}: {shares} shares @ ₹{buy_price:.2f}")
        except:
            pass
    state["pending_buys"] = []

    # 4. Scan Market & Calculate Stockwise Mark-to-Market (MTM)
    new_buys = []
    new_sells = []
    current_portfolio_value = state["liquid_cash"]
    unrealized_pnl = 0
    stockwise_details = []

    print("Scanning market for signals and building stockwise metrics...")
    for ticker in tickers:
        try:
            df = yf.download(ticker, period="1y", interval="1d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
            if len(df) < 200: continue
            
            close_price = float(df.iloc[-1]['Close'])
            
            # Stockwise PnL Tracking for active positions
            for pos in state["positions"]:
                if pos['ticker'] == ticker:
                    current_val = pos['shares'] * close_price
                    pnl_rs = current_val - pos['invested']
                    pnl_pct = (pnl_rs / pos['invested']) * 100 if pos['invested'] > 0 else 0
                    
                    stockwise_details.append({
                        "ticker": ticker.replace('.NS', ''),
                        "entry": pos['buy_price'],
                        "cmp": close_price,
                        "shares": pos['shares'],
                        "invested": pos['invested'],
                        "current_val": current_val,
                        "pnl_rs": pnl_rs,
                        "pnl_pct": pnl_pct
                    })
                    
                    current_portfolio_value += current_val
                    unrealized_pnl += pnl_rs

            # Technical Indicators
            df['EMA_200'] = ta.ema(df['Close'], length=200)
            sti = ta.supertrend(df['High'], df['Low'], df['Close'], length=10, multiplier=3)
            if sti is None or sti.empty: continue
            df = pd.concat([df, sti], axis=1)
            dir_col = [c for c in sti.columns if 'SUPERTd' in c][0]
            
            df['20d_High'] = df['High'].rolling(window=20).max().shift(1)
            df['20d_Low'] = df['Low'].rolling(window=20).min().shift(1)
            df['Box_Width'] = (df['20d_High'] - df['20d_Low']) / df['20d_Low']

            last = df.iloc[-1]
            prev = df.iloc[-2]
            
            # Signals
            if (last['Close'] > last['EMA_200'] and last['Box_Width'] < 0.15 and 
                last['Close'] > last['20d_High'] and last[dir_col] == 1 and prev[dir_col] == -1):
                new_buys.append(ticker)
                
            if (last[dir_col] == -1 and prev[dir_col] == 1):
                if any(p['ticker'] == ticker for p in state["positions"]):
                    new_sells.append(ticker)
        except:
            pass

    state["pending_buys"] = new_buys
    state["pending_sells"] = new_sells
    state["last_run_date"] = today_str
    
    save_state(state)
    
    total_trades = len(state["history"])
    win_rate = sum(1 for t in state["history"] if t["profit"] > 0) / total_trades * 100 if total_trades > 0 else 0
    total_net = (current_portfolio_value - INITIAL_CAPITAL)
    
    return {
        "executed": executed_today,
        "new_buys": new_buys,
        "new_sells": new_sells,
        "liquid_cash": state["liquid_cash"],
        "unrealized_pnl": unrealized_pnl,
        "total_value": current_portfolio_value,
        "total_net": total_net,
        "win_rate": win_rate,
        "active_slots": len(state["positions"]),
        "positions_table": stockwise_details
    }

def send_email(report):
    if not report: return
    
    sender = os.environ.get("EMAIL_USER")
    password = os.environ.get("EMAIL_PASS")
    receivers_str = os.environ.get("EMAIL_RECEIVERS")
    
    if not sender or not password or not receivers_str: 
        print("Missing email configuration.")
        return

    # Build HTML Stockwise Open Positions Table
    table_rows = ""
    for pos in report['positions_table']:
        color = "#28a745" if pos['pnl_rs'] >= 0 else "#dc3545"
        sign = "+" if pos['pnl_rs'] >= 0 else ""
        table_rows += f"""
        <tr>
            <td style="padding: 8px; border: 1px solid #ddd;"><b>{pos['ticker']}</b></td>
            <td style="padding: 8px; border: 1px solid #ddd;">₹{pos['entry']:,.2f}</td>
            <td style="padding: 8px; border: 1px solid #ddd;">₹{pos['cmp']:,.2f}</td>
            <td style="padding: 8px; border: 1px solid #ddd;">{pos['shares']}</td>
            <td style="padding: 8px; border: 1px solid #ddd;">₹{pos['invested']:,.2f}</td>
            <td style="padding: 8px; border: 1px solid #ddd; color: {color}; font-weight: bold;">
                {sign}₹{pos['pnl_rs']:,.2f} ({sign}{pos['pnl_pct']:.2f}%)
            </td>
        </tr>
        """
        
    positions_html = f"""
    <table style="width: 100%; border-collapse: collapse; font-family: Arial, sans-serif;">
        <tr style="background-color: #f2f2f2; text-align: left;">
            <th style="padding: 8px; border: 1px solid #ddd;">Stock</th>
            <th style="padding: 8px; border: 1px solid #ddd;">Entry</th>
            <th style="padding: 8px; border: 1px solid #ddd;">CMP</th>
            <th style="padding: 8px; border: 1px solid #ddd;">Qty</th>
            <th style="padding: 8px; border: 1px solid #ddd;">Invested</th>
            <th style="padding: 8px; border: 1px solid #ddd;">Unrealized P&L</th>
        </tr>
        {table_rows}
    </table>
    """ if table_rows else "<p>No active positions held.</p>"

    # Warning tag if slots are full
    buy_note = ""
    if report['active_slots'] >= MAX_SLOTS and report['new_buys']:
        buy_note = " <span style='color: #dc3545;'>(Will be skipped tomorrow: 5/5 Slots Full)</span>"

    msg = MIMEMultipart()
    msg['Subject'] = f"Algo Trader - ₹{report['total_value']:,.2f} ({datetime.now().strftime('%d %b')})"
    msg['From'] = sender
    msg['To'] = receivers_str

    body = f"""
    <div style="font-family: Arial, sans-serif; color: #333;">
        <h2>Daily Portfolio Overview</h2>
        <ul>
            <li><b>Total Equity:</b> ₹{report['total_value']:,.2f}</li>
            <li><b>Liquid Cash Yielding:</b> ₹{report['liquid_cash']:,.2f}</li>
            <li><b>Unrealized P&L:</b> ₹{report['unrealized_pnl']:,.2f}</li>
            <li><b>Total Net Realized Profit:</b> ₹{report['total_net']:,.2f}</li>
            <li><b>Active Slots:</b> {report['active_slots']} / 5</li>
        </ul>
        
        <h3>1. Active Stockwise Positions</h3>
        {positions_html}
        
        <h3>2. Executed Today (At Open)</h3>
        <p>{'<br>'.join(report['executed']) if report['executed'] else 'No trades executed today.'}</p>
        
        <h3>3. Tomorrow's Action Plan (At Open)</h3>
        <p><b>SELL ORDERS:</b> {', '.join(report['new_sells']) if report['new_sells'] else 'None'}</p>
        <p><b>BUY ORDERS:</b> {', '.join(report['new_buys']) if report['new_buys'] else 'None'}{buy_note}</p>
    </div>
    """

    msg.attach(MIMEText(body, 'html'))
    receiver_list = [r.strip() for r in receivers_str.split(',')]

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.send_message(msg, from_addr=sender, to_addrs=receiver_list)

if __name__ == "__main__":
    report = run_engine()
    if report:
        print("Engine run successful. Email report sent.")
        send_email(report)
