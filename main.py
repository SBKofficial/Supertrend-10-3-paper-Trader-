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
# Assuming ~6.5% annual yield for Liquid Funds (0.065 / 365)
LIQUID_DAILY_RATE = 0.065 / 365  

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
                sell_price = float(df.iloc[-1]['Open']) # Executed at today's open
                
                revenue = pos['shares'] * sell_price
                profit = revenue - pos['invested']
                state["liquid_cash"] += revenue
                
                executed_today.append(f"SOLD {pos['ticker']} @ ₹{sell_price:.2f} | PnL: ₹{profit:.2f}")
                state["history"].append({"ticker": pos['ticker'], "profit": profit, "date": today_str})
            except:
                remaining_positions.append(pos) # Keep if data fails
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

    # 4. Scan for Tomorrow's Signals (Using Today's Close)
    new_buys = []
    new_sells = []
    current_portfolio_value = state["liquid_cash"]
    unrealized_pnl = 0

    print("Scanning market for tomorrow's signals...")
    for ticker in tickers:
        try:
            df = yf.download(ticker, period="1y", interval="1d", progress=False)
            if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.droplevel(1)
            if len(df) < 200: continue
            
            close_price = float(df.iloc[-1]['Close'])
            
            # Update MTM (Mark to Market) for active positions
            for pos in state["positions"]:
                if pos['ticker'] == ticker:
                    current_value = pos['shares'] * close_price
                    current_portfolio_value += current_value
                    unrealized_pnl += (current_value - pos['invested'])

            # Indicators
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
            
            # Buy Trigger
            if (last['Close'] > last['EMA_200'] and last['Box_Width'] < 0.15 and 
                last['Close'] > last['20d_High'] and last[dir_col] == 1 and prev[dir_col] == -1):
                new_buys.append(ticker)
                
            # Sell Trigger (Only care if we own it)
            if (last[dir_col] == -1 and prev[dir_col] == 1):
                if any(p['ticker'] == ticker for p in state["positions"]):
                    new_sells.append(ticker)
        except:
            pass

    state["pending_buys"] = new_buys
    state["pending_sells"] = new_sells
    state["last_run_date"] = today_str
    
    save_state(state)
    
    # Calculate Insights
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
        "active_slots": len(state["positions"])
    }

def send_email(report):
    if not report: return
    
    sender = os.environ.get("EMAIL_USER")
    password = os.environ.get("EMAIL_PASS")
    receivers_str = os.environ.get("EMAIL_RECEIVERS")
    
    if not sender or not password or not receivers_str: 
        print("Email credentials or receivers not found in environment variables.")
        return

    msg = MIMEMultipart()
    msg['Subject'] = f"Algo Paper Trader - ₹{report['total_value']:,.2f} ({datetime.now().strftime('%d %b')})"
    msg['From'] = sender
    msg['To'] = receivers_str

    body = f"""
    <h2>Daily Portfolio Overview</h2>
    <ul>
        <li><b>Total Capital:</b> ₹{report['total_value']:,.2f}</li>
        <li><b>Liquid Fund Balance:</b> ₹{report['liquid_cash']:,.2f}</li>
        <li><b>Open Positions PnL:</b> ₹{report['unrealized_pnl']:,.2f}</li>
        <li><b>All-Time Net Profit:</b> ₹{report['total_net']:,.2f}</li>
        <li><b>Historical Win Rate:</b> {report['win_rate']:.1f}%</li>
        <li><b>Active Slots Used:</b> {report['active_slots']} / 5</li>
    </ul>
    
    <h3>1. Trades Executed Today (At Open)</h3>
    <p>{'<br>'.join(report['executed']) if report['executed'] else 'No trades executed today.'}</p>
    
    <h3>2. Actions Required for Tomorrow (At Open)</h3>
    <p><b>SELL ORDERS:</b> {', '.join(report['new_sells']) if report['new_sells'] else 'None'}</p>
    <p><b>BUY ORDERS:</b> {', '.join(report['new_buys']) if report['new_buys'] else 'None'}</p>
    
    <p><i>Note: The system will automatically execute these in tomorrow's simulation.</i></p>
    """

    msg.attach(MIMEText(body, 'html'))
    
    # Safely convert comma-separated string into a list for SMTP delivery
    receiver_list = [r.strip() for r in receivers_str.split(',')]

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.send_message(msg, from_addr=sender, to_addrs=receiver_list)


if __name__ == "__main__":
    report = run_engine()
    if report:
        print("Engine run successful. Sending Daily Report...")
        send_email(report)
