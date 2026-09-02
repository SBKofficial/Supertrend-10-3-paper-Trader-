import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import urllib.request
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

def run_scanner():
    url = 'https://archives.nseindia.com/content/indices/ind_nifty500list.csv'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        tickers = (pd.read_csv(response)['Symbol'] + '.NS').tolist()

    buy_alerts = []

    for ticker in tickers:
        try:
            df = yf.download(ticker, period="1y", interval="1d", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
                
            if len(df) < 200: continue
                
            df['EMA_200'] = ta.ema(df['Close'], length=200)
            sti = ta.supertrend(df['High'], df['Low'], df['Close'], length=10, multiplier=3)
            if sti is None or sti.empty: continue
            
            df = pd.concat([df, sti], axis=1)
            dir_col = [c for c in sti.columns if 'SUPERTd' in c][0]
            
            df['20d_High'] = df['High'].rolling(window=20).max().shift(1)
            df['20d_Low'] = df['Low'].rolling(window=20).min().shift(1)
            df['Box_Width'] = (df['20d_High'] - df['20d_Low']) / df['20d_Low']

            last_row = df.iloc[-1]
            prev_row = df.iloc[-2]
            
            if (last_row['Close'] > last_row['EMA_200'] and 
                last_row['Box_Width'] < 0.15 and 
                last_row['Close'] > last_row['20d_High'] and 
                last_row[dir_col] == 1 and 
                prev_row[dir_col] == -1):
                
                buy_alerts.append({
                    'Ticker': ticker.replace('.NS', ''),
                    'Closing Price (₹)': round(last_row['Close'], 2)
                })
        except:
            pass
            
    return buy_alerts

def send_email(alerts):
    # Updated to match your exact GitHub secret names
    sender = os.environ.get("EMAIL_USER")
    password = os.environ.get("EMAIL_PASS")
    receiver = sender  # Sending to itself
    
    if not sender or not password:
        print("Email credentials not found in environment variables.")
        return

    msg = MIMEMultipart()
    msg['Subject'] = f"NSE Breakout Alerts - {datetime.now().strftime('%Y-%m-%d')}"
    msg['From'] = sender
    msg['To'] = receiver

    if alerts:
        df_alerts = pd.DataFrame(alerts)
        html_table = df_alerts.to_html(index=False, border=1, justify='center')
        body = f"<h2>Confirmed Breakouts for Tomorrow</h2><br>{html_table}"
    else:
        body = "<h2>No valid setups found today. Keep your capital safe.</h2>"

    msg.attach(MIMEText(body, 'html'))

    # Using Gmail's SMTP server
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, password)
        server.send_message(msg)

if __name__ == "__main__":
    print("Starting market scan...")
    signals = run_scanner()
    print(f"Scan complete. Found {len(signals)} signals. Sending email...")
    send_email(signals)
    print("Process finished successfully.")
