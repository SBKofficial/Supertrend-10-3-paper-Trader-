import io
import zipfile
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import yfinance as yf


NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _create_nse_session():
    sess = requests.Session()
    sess.headers.update(NSE_HEADERS)
    try:
        sess.get("https://www.nseindia.com", timeout=8)
    except Exception:
        pass
    return sess


def fetch_nse_live_snapshot():
    """
    Fetches live NSE quotes for NIFTY SMALLCAP 100, NIFTY 50, and LIQUIDCASE
    directly from NSE India's APIs when runner IP is permitted.
    """
    sess = _create_nse_session()
    quotes = {}
    market_date_str = None
    nifty_close = None

    for idx_name in ["NIFTY%20SMALLCAP%20100", "NIFTY%2050"]:
        url = f"https://www.nseindia.com/api/equity-stockIndices?index={idx_name}"
        try:
            r = sess.get(url, timeout=8)
            if r.status_code != 200:
                continue
            payload = r.json()
            ts = payload.get("timestamp", "")
            if ts and not market_date_str:
                dt_part = ts.split(" ")[0]
                market_date_str = datetime.strptime(dt_part, "%d-%b-%Y").strftime("%Y-%m-%d")

            for item in payload.get("data", []):
                sym = str(item.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                if sym == "NIFTY 50":
                    nifty_close = float(item.get("lastPrice", 0) or 0)
                    continue
                op = float(item.get("open", 0) or 0)
                hi = float(item.get("dayHigh", 0) or 0)
                lo = float(item.get("dayLow", 0) or 0)
                cl = float(item.get("lastPrice", 0) or 0)
                vol = float(item.get("totalTradedVolume", 0) or 0)
                if cl > 0:
                    quotes[f"{sym}.NS"] = {
                        "Open": op if op > 0 else cl,
                        "High": max(hi, cl),
                        "Low": lo if lo > 0 else cl,
                        "Close": cl,
                        "Volume": vol,
                    }
        except Exception:
            continue

    try:
        r_etf = sess.get("https://www.nseindia.com/api/quote-equity?symbol=LIQUIDCASE", timeout=8)
        if r_etf.status_code == 200:
            p_info = r_etf.json().get("priceInfo", {})
            intra = p_info.get("intraDayHighLow", {})
            op = float(p_info.get("open", 0) or 0)
            cl = float(p_info.get("lastPrice", 0) or 0)
            hi = float(intra.get("max", cl) or cl)
            lo = float(intra.get("min", cl) or cl)
            if cl > 0:
                quotes["LIQUIDCASE.NS"] = {
                    "Open": op if op > 0 else cl,
                    "High": max(hi, cl),
                    "Low": lo if lo > 0 else cl,
                    "Close": cl,
                    "Volume": 100000.0,
                }
    except Exception:
        pass

    return market_date_str, nifty_close, quotes


def fetch_latest_nse_bhavcopy(max_lookback_days=6):
    """
    Downloads the latest official NSE UDiFF CM Bhavcopy CSV zip directly from
    nsearchives.nseindia.com (zero Yahoo index lag after 5:30 PM IST).
    """
    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    for offset in range(max_lookback_days):
        dt = ist_now - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        date_str = dt.strftime("%Y-%m-%d")
        url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
        try:
            resp = requests.get(url, headers=NSE_HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csv_names:
                    continue
                with zf.open(csv_names[0]) as f:
                    df = pd.read_csv(f)

            if "SctySrs" in df.columns:
                df = df[df["SctySrs"].isin(["EQ", "BE", "BZ", "SM", "ST"])]

            quotes = {}
            for _, row in df.iterrows():
                sym = str(row.get("TckrSymb", "")).strip().upper()
                if not sym:
                    continue
                op = float(row.get("OpnPric", 0) or 0)
                hi = float(row.get("HghPric", 0) or 0)
                lo = float(row.get("LwPric", 0) or 0)
                cl = float(row.get("ClsPric", 0) or 0)
                vol = float(row.get("TtlTradgVol", 0) or 0)
                if cl > 0:
                    quotes[f"{sym}.NS"] = {
                        "Open": op if op > 0 else cl,
                        "High": hi if hi > 0 else cl,
                        "Low": lo if lo > 0 else cl,
                        "Close": cl,
                        "Volume": vol,
                    }
            if len(quotes) > 500:
                return date_str, quotes
        except Exception:
            continue

    return None, {}


def _probe_yf_live_session():
    """
    Fast multi-probe check via yfinance during market hours when NSE live API
    blocks datacenter runner IPs.
    """
    probes = ["RELIANCE.NS", "HDFCBANK.NS", "TCS.NS", "^NSEI"]
    try:
        raw = yf.download(probes, period="5d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
        if raw.empty:
            return None, None
        latest_dt = None
        for sym in probes:
            try:
                s = raw[sym]["Close"].dropna() if isinstance(raw.columns, pd.MultiIndex) else raw["Close"].dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                if len(s) > 0 and (latest_dt is None or s.index[-1] > latest_dt):
                    latest_dt = s.index[-1]
            except Exception:
                continue
        nifty_close = None
        try:
            ns = raw["^NSEI"]["Close"].dropna() if isinstance(raw.columns, pd.MultiIndex) else raw["Close"].dropna()
            if len(ns) > 0:
                nifty_close = float(ns.iloc[-1])
        except Exception:
            pass
        return (latest_dt.strftime("%Y-%m-%d") if latest_dt else None), nifty_close
    except Exception:
        return None, None


def get_direct_nse_feed():
    """
    1. During market hours (09:15-15:35 IST), uses NSE Live API or yfinance live probe
       so today's intraday session never gets downgraded to yesterday's EOD Bhavcopy.
    2. After market close, prioritizes Official NSE UDiFF EOD Bhavcopy.
    """
    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    today_str = ist_now.strftime("%Y-%m-%d")
    ist_mins = ist_now.hour * 60 + ist_now.minute
    in_market_hours = (ist_now.weekday() < 5) and ((9 * 60 + 15) <= ist_mins <= (15 * 60 + 35))

    live_date, nifty_close, live_quotes = fetch_nse_live_snapshot()

    # If NSE Live API returned today's live session, use it immediately
    if live_date == today_str and live_quotes:
        return live_date, nifty_close, live_quotes, "NSE_LIVE_API"

    # If we are inside market hours and NSE Live API was blocked (403), probe yfinance for today's live bar
    if in_market_hours:
        yf_date, yf_nifty = _probe_yf_live_session()
        if yf_date == today_str:
            return yf_date, (nifty_close or yf_nifty), live_quotes, "YF_LIVE_INTRADAY"

    # Otherwise (after market hours / weekends), use Official NSE UDiFF EOD Bhavcopy
    bhav_date, bhav_quotes = fetch_latest_nse_bhavcopy(max_lookback_days=6)
    if bhav_date and (not live_date or bhav_date >= live_date):
        merged = dict(live_quotes)
        merged.update(bhav_quotes)
        return bhav_date, nifty_close, merged, "NSE_BHAVCOPY"

    if live_date and live_quotes:
        return live_date, nifty_close, live_quotes, "NSE_LIVE_API"

    return None, None, {}, "FALLBACK_YF"
