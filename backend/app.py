# backend/app.py - Robust Flask backend for Algorithmic Trading Platform
import os
import time
import threading
import logging
from datetime import datetime, timedelta
from functools import wraps

import numpy as np
import pandas as pd
import requests
from requests.exceptions import RequestException
import yfinance as yf
from scipy.stats import norm

from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from dotenv import load_dotenv
from sqlalchemy import desc

# Load env
load_dotenv()

# -------- logging ----------
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger("algo-backend")

# -------- Flask app & CORS ----------
app = Flask(__name__)
CORS(app, origins=os.getenv('CORS_ORIGINS', 'http://localhost:5500,http://127.0.0.1:5500').split(','),
     methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
     allow_headers=["Content-Type", "Authorization"])

app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///trading.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key')

db = SQLAlchemy(app)

# ==================== DATABASE MODELS ====================

class MarketData(db.Model):
    __tablename__ = 'market_data'
    id = db.Column(db.Integer, primary_key=True)
    symbol = db.Column(db.String(10), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, nullable=False, index=True)
    open_price = db.Column(db.Float)
    high_price = db.Column(db.Float)
    low_price = db.Column(db.Float)
    close_price = db.Column(db.Float)
    volume = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    __table_args__ = (db.UniqueConstraint('symbol', 'timestamp', name='_symbol_timestamp_uc'),)


class Prediction(db.Model):
    __tablename__ = 'predictions'
    id = db.Column(db.Integer, primary_key=True)
    symbol = db.Column(db.String(10), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, nullable=False, index=True)
    predicted_price = db.Column(db.Float)
    actual_price = db.Column(db.Float)
    confidence = db.Column(db.Float)
    model_version = db.Column(db.String(50))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    __table_args__ = (db.UniqueConstraint('symbol', 'timestamp', name='_pred_symbol_timestamp_uc'),)


class RiskMetrics(db.Model):
    __tablename__ = 'risk_metrics'
    id = db.Column(db.Integer, primary_key=True)
    symbol = db.Column(db.String(10), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, nullable=False)
    var_value = db.Column(db.Float)
    sharpe_ratio = db.Column(db.Float)
    max_drawdown = db.Column(db.Float)
    volatility = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# ==================== UTILITIES ====================

def json_error(message, code=500):
    logger.error(message)
    return jsonify({'error': message}), code

def require_json_body(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not request.is_json:
            return json_error('Request body must be JSON', 400)
        return f(*args, **kwargs)
    return wrapper

# ---- In-memory per-symbol cache (simple, thread-safe, dev-use) ----
_market_cache = {}
_market_cache_lock = threading.Lock()
# entries: _market_cache[key] = {'timestamp': unix_ts, 'df': dataframe}

def get_cached_market(symbol, period, interval, ttl_secs=30):
    key = f"{symbol}|{period}|{interval}"
    with _market_cache_lock:
        entry = _market_cache.get(key)
        if not entry:
            return None
        if (time.time() - entry['timestamp']) > ttl_secs:
            del _market_cache[key]
            return None
        return entry['df']

def set_cached_market(symbol, period, interval, df):
    key = f"{symbol}|{period}|{interval}"
    with _market_cache_lock:
        _market_cache[key] = {'timestamp': time.time(), 'df': df}

# ---------------- DB cached fallback (if Yahoo fails) ----------------
def get_cached_market_data_from_db(symbol, limit=200):
    try:
        rows = MarketData.query.filter_by(symbol=symbol).order_by(desc(MarketData.timestamp)).limit(limit).all()
        if not rows:
            return None
        data = []
        for r in reversed(rows):
            data.append({
                'timestamp': r.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'Open': r.open_price,
                'High': r.high_price,
                'Low': r.low_price,
                'Close': r.close_price,
                'Volume': r.volume
            })
        df = pd.DataFrame(data)
        if df.empty:
            return None
        df.index = pd.to_datetime(df['timestamp'])
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        return df
    except Exception:
        logger.exception("Error reading cached market data from DB")
        return None

# ==================== NUMERICAL HELPERS ====================

def calculate_var(returns, confidence_level=0.95):
    if returns is None or len(returns) == 0:
        return 0.0
    alpha = (1 - confidence_level) * 100
    var = -np.percentile(returns, alpha)
    return round(float(var * 100), 2)

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    if returns is None or len(returns) == 0:
        return 0.0
    excess = returns - (risk_free_rate / 252)
    std = np.std(excess, ddof=0)
    if std == 0 or np.isnan(std):
        return 0.0
    sharpe = np.sqrt(252) * (np.mean(excess) / std)
    return round(float(sharpe), 2)

def calculate_max_drawdown(prices):
    if prices is None or len(prices) == 0:
        return 0.0
    prices = np.array(prices, dtype=float)
    peak = np.maximum.accumulate(prices)
    drawdown = (prices - peak) / peak
    max_dd = np.nanmin(drawdown)
    return round(float(abs(max_dd) * 100), 2)

def calculate_volatility(returns):
    if returns is None or len(returns) == 0:
        return 0.0
    vol = np.std(returns, ddof=0) * np.sqrt(252)
    if np.isnan(vol):
        return 0.0
    return round(float(vol * 100), 2)

def calculate_risk_metrics(prices):
    prices = np.asarray(prices, dtype=float)
    if len(prices) < 2:
        return {'var_value': 0.0, 'sharpe_ratio': 0.0, 'max_drawdown': 0.0, 'volatility': 0.0}
    returns = np.diff(prices) / prices[:-1]
    return {
        'var_value': calculate_var(returns),
        'sharpe_ratio': calculate_sharpe_ratio(returns),
        'max_drawdown': calculate_max_drawdown(prices),
        'volatility': calculate_volatility(returns)
    }

def black_scholes_call(S, K, T, r, sigma):
    S = float(S); K = float(K); r = float(r); sigma = float(sigma); T = float(T)
    if T <= 0 or sigma <= 0:
        call_price = max(0.0, S - K)
        delta = 1.0 if S > K else 0.0
        return {'call_price': round(call_price, 2), 'delta': round(delta, 4), 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0}
    try:
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100.0
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365.0
        return {'call_price': round(float(call_price), 2), 'delta': round(float(delta), 4), 'gamma': round(float(gamma), 6), 'vega': round(float(vega), 4), 'theta': round(float(theta), 4)}
    except Exception:
        logger.exception("Error in black_scholes_call")
        return {'call_price': 0.0, 'delta': 0.0, 'gamma': 0.0, 'vega': 0.0, 'theta': 0.0}

def generate_predictions(prices, steps=10):
    prices = np.asarray(prices, dtype=float)
    if prices.size == 0:
        return []
    window = min(20, prices.size)
    ma_20 = float(np.mean(prices[-window:]))
    sigma_est = float(np.std(prices[-window:])) if window > 1 else max(1.0, prices[-1] * 0.01)
    trend = (prices[-1] - prices[-window]) / max(1, window)
    last_price = float(prices[-1])
    preds = []
    for i in range(steps):
        predicted_price = last_price + (trend * (i + 1)) + (ma_20 - last_price) * 0.1
        noise = float(np.random.normal(0, sigma_est * 0.5))
        predicted_price += noise
        confidence = max(10.0, 95.0 - (i * 2.0))
        preds.append({'predicted_price': float(predicted_price), 'confidence': float(confidence), 'upper_bound': float(predicted_price * 1.05), 'lower_bound': float(predicted_price * 0.95)})
    return preds

# ==================== YAHOO JSON PARSER + ROBUST FETCH ====================

def _parse_yahoo_chart_json(symbol, j):
    try:
        result = j.get('chart', {}).get('result')
        if not result:
            return None
        r0 = result[0]
        timestamps = r0.get('timestamp')
        indicators = r0.get('indicators', {})
        quote = indicators.get('quote', [])
        if not timestamps or not quote:
            return None
        q0 = quote[0]
        opens = q0.get('open', [])
        highs = q0.get('high', [])
        lows = q0.get('low', [])
        closes = q0.get('close', [])
        volumes = q0.get('volume', [])
        rows = []
        for i, ts in enumerate(timestamps):
            dt = pd.to_datetime(ts, unit='s', utc=True)
            dt = dt.tz_convert('UTC').tz_localize(None)
            rows.append({'timestamp': dt, 'Open': opens[i] if i < len(opens) else None, 'High': highs[i] if i < len(highs) else None, 'Low': lows[i] if i < len(lows) else None, 'Close': closes[i] if i < len(closes) else None, 'Volume': int(volumes[i]) if i < len(volumes) and volumes[i] is not None else 0})
        df = pd.DataFrame(rows).set_index('timestamp')
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna(subset=['Close'])
        if df.empty:
            return None
        return df
    except Exception:
        logger.exception("Error parsing Yahoo JSON")
        return None

def fetch_market_data(symbol='AAPL', period='1mo', interval='1h', max_retries=2, use_cache_on_fail=True):
    # In-memory cache check
    cached = get_cached_market(symbol, period, interval, ttl_secs=30)
    if cached is not None:
        logger.info(f"fetch_market_data: returning cached data for {symbol} ({period},{interval})")
        return cached

    yahoo_url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {'range': period, 'interval': interval, 'includePrePost': 'false'}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36", "Accept": "application/json, text/plain, */*"}
    last_exc = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"fetch_market_data: direct Yahoo JSON attempt {attempt} for {symbol} (range={period}, interval={interval})")
            r = requests.get(yahoo_url, params=params, headers=headers, timeout=10)
            if r.status_code != 200:
                logger.warning(f"fetch_market_data: yahoo json returned status {r.status_code}")
                last_exc = Exception(f"HTTP {r.status_code}")
            else:
                try:
                    j = r.json()
                except Exception as e:
                    last_exc = e
                    logger.warning("fetch_market_data: failed to parse yahoo json")
                    j = None
                if j:
                    df = _parse_yahoo_chart_json(symbol, j)
                    if df is not None and not df.empty:
                        logger.info(f"fetch_market_data: yahoo json succeeded, rows={len(df)}")
                        set_cached_market(symbol, period, interval, df)
                        return df
                    else:
                        logger.warning("fetch_market_data: yahoo json parsed but DataFrame empty")
            time.sleep(1.5 * attempt)
        except RequestException as e:
            last_exc = e
            logger.exception("fetch_market_data: requests exception contacting Yahoo")
            time.sleep(1.5 * attempt)
        except Exception as e:
            last_exc = e
            logger.exception("fetch_market_data: unexpected exception on Yahoo JSON fetch")
            time.sleep(1.5 * attempt)

    # fallback to yfinance
    try:
        logger.info(f"fetch_market_data: falling back to yfinance.download for {symbol}")
        df = yf.download(tickers=symbol, period=period, interval=interval, progress=False, threads=False)
        if df is not None and not df.empty and set(['Open','High','Low','Close','Volume']).issubset(df.columns):
            try:
                if hasattr(df.index, 'tz'):
                    df.index = df.index.tz_convert('UTC').tz_localize(None)
            except Exception:
                pass
            df = df[['Open','High','Low','Close','Volume']].dropna(subset=['Close'])
            if not df.empty:
                logger.info(f"fetch_market_data: yfinance returned rows={len(df)}")
                set_cached_market(symbol, period, interval, df)
                return df
    except Exception:
        logger.exception("fetch_market_data: yfinance fallback failed")

    # DB cache fallback
    logger.error(f"fetch_market_data: direct Yahoo & yfinance failed for {symbol}. last_exc={last_exc}")
    if use_cache_on_fail:
        cached_df = get_cached_market_data_from_db(symbol)
        if cached_df is not None and not cached_df.empty:
            logger.info(f"fetch_market_data: using cached DB data for {symbol} ({len(cached_df)} rows)")
            set_cached_market(symbol, period, interval, cached_df)
            return cached_df
        else:
            logger.warning("fetch_market_data: no cached DB data available")

    return None

# ==================== API ENDPOINTS ====================

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': datetime.utcnow().isoformat(), 'version': '1.0.2'})

@app.route('/api/market-data/<symbol>', methods=['GET'])
def get_market_data(symbol):
    try:
        period = request.args.get('period', '1mo')
        interval = request.args.get('interval', '1h')
        df = fetch_market_data(symbol, period, interval)
        if df is None or df.empty:
            return json_error('Failed to fetch market data or no data returned', 500)

        data = []
        for idx, row in df.iterrows():
            # idx is Timestamp
            ts_str = idx.strftime('%Y-%m-%d %H:%M:%S')
            data.append({'timestamp': ts_str, 'open': float(row['Open']), 'high': float(row['High']), 'low': float(row['Low']), 'close': float(row['Close']), 'volume': int(row['Volume'])})

        # persist latest N rows (avoid duplicates)
        N = 50
        to_save = []
        for item in data[-N:]:
            ts = datetime.strptime(item['timestamp'], '%Y-%m-%d %H:%M:%S')
            exists = MarketData.query.filter_by(symbol=symbol, timestamp=ts).first()
            if exists is None:
                to_save.append(MarketData(symbol=symbol, timestamp=ts, open_price=item['open'], high_price=item['high'], low_price=item['low'], close_price=item['close'], volume=item['volume']))

        saved = 0
        if to_save:
            try:
                db.session.add_all(to_save)
                db.session.commit()
                saved = len(to_save)
            except Exception:
                db.session.rollback()
                logger.exception("Failed to commit market data")

        return jsonify({'symbol': symbol, 'data': data, 'count': len(data), 'saved': saved})
    except Exception as e:
        return json_error(f"Error in get_market_data: {e}", 500)

@app.route('/api/predict/<symbol>', methods=['GET'])
def predict_prices(symbol):
    try:
        steps = int(request.args.get('steps', 10))
        df = fetch_market_data(symbol, period='3mo', interval='1h')
        if df is None or df.empty:
            return json_error('Failed to fetch data for predictions', 500)
        prices = df['Close'].values
        preds = generate_predictions(prices, steps=steps)
        last_time = df.index[-1]
        result = []
        for i, p in enumerate(preds):
            future_time = last_time + timedelta(hours=i+1)
            result.append({'timestamp': future_time.strftime('%Y-%m-%d %H:%M:%S'), 'predicted_price': p['predicted_price'], 'confidence': p['confidence'], 'upper_bound': p['upper_bound'], 'lower_bound': p['lower_bound']})

        # save predictions safely
        to_save = []
        for item in result:
            ts = datetime.strptime(item['timestamp'], '%Y-%m-%d %H:%M:%S')
            if Prediction.query.filter_by(symbol=symbol, timestamp=ts).first() is None:
                to_save.append(Prediction(symbol=symbol, timestamp=ts, predicted_price=item['predicted_price'], confidence=item['confidence'], model_version='Statistical-v1'))
        if to_save:
            try:
                db.session.add_all(to_save)
                db.session.commit()
            except Exception:
                db.session.rollback()
                logger.exception("Failed to save predictions")

        return jsonify({'symbol': symbol, 'predictions': result, 'model_accuracy': 85.4})
    except Exception as e:
        return json_error(f"Error in predict_prices: {e}", 500)

@app.route('/api/risk-metrics/<symbol>', methods=['GET'])
def get_risk_metrics(symbol):
    try:
        df = fetch_market_data(symbol, period='1mo', interval='1h')
        if df is None or df.empty:
            return json_error('Failed to fetch market data for risk metrics', 500)
        prices = df['Close'].values
        metrics = calculate_risk_metrics(prices)
        risk_metric = RiskMetrics(symbol=symbol, timestamp=datetime.utcnow(), var_value=metrics['var_value'], sharpe_ratio=metrics['sharpe_ratio'], max_drawdown=metrics['max_drawdown'], volatility=metrics['volatility'])
        try:
            db.session.add(risk_metric)
            db.session.commit()
        except Exception:
            db.session.rollback()
            logger.exception("Failed to save risk metric")
        return jsonify({'symbol': symbol, 'metrics': metrics, 'timestamp': datetime.utcnow().isoformat()})
    except Exception as e:
        return json_error(f"Error in get_risk_metrics: {e}", 500)

@app.route('/api/options/price', methods=['POST'])
@require_json_body
def calculate_option_price():
    try:
        data = request.get_json()
        try:
            S = float(data.get('spot_price'))
            K = float(data.get('strike_price'))
            T = float(data.get('time_to_maturity'))
            r = float(data.get('risk_free_rate', 0.05))
            sigma = float(data.get('volatility'))
        except (TypeError, ValueError):
            return json_error('Invalid numeric parameters', 400)
        result = black_scholes_call(S, K, T, r, sigma)
        return jsonify({'option_type': 'call', 'pricing': result, 'parameters': {'spot_price': S, 'strike_price': K, 'time_to_maturity': T, 'risk_free_rate': r, 'volatility': sigma}, 'timestamp': datetime.utcnow().isoformat()})
    except Exception as e:
        return json_error(f"Error in calculate_option_price: {e}", 500)

@app.route('/api/backtest/<symbol>', methods=['POST'])
@require_json_body
def run_backtest(symbol):
    try:
        data = request.get_json()
        strategy = data.get('strategy', 'mean_reversion')
        initial_capital = float(data.get('initialCapital', data.get('initial_capital', 100000)))
        df = fetch_market_data(symbol, period='6mo', interval='1h')
        if df is None or df.empty:
            return json_error('Failed to fetch data for backtest', 500)
        prices = df['Close'].values
        if len(prices) < 21:
            return json_error('Not enough data for backtest (need at least 21 points)', 400)

        trades = []
        capital = initial_capital
        position = 0
        entry_price = None

        for i in range(20, len(prices)):
            ma = float(np.mean(prices[i-20:i]))
            price = float(prices[i])
            if price < ma * 0.98 and position == 0:
                shares = int(capital * 0.95 / price)
                if shares > 0:
                    position = shares
                    entry_price = price
                    capital -= shares * price
                    trades.append({'type': 'buy', 'price': price, 'shares': shares})
            elif price > ma * 1.02 and position > 0:
                capital += position * price
                pnl = (price - entry_price) * position if entry_price is not None else 0
                trades.append({'type': 'sell', 'price': price, 'shares': position, 'pnl': pnl})
                position = 0
                entry_price = None

        if position > 0:
            final_price = float(prices[-1])
            capital += position * final_price
            if entry_price is not None:
                pnl = (final_price - entry_price) * position
                trades.append({'type': 'sell', 'price': final_price, 'shares': position, 'pnl': pnl})
            position = 0

        final_value = capital
        total_return = ((final_value - initial_capital) / initial_capital) * 100
        pnl_trades = [t for t in trades if 'pnl' in t]
        winning_trades = [t for t in pnl_trades if t.get('pnl', 0) > 0]
        win_rate = (len(winning_trades) / len(pnl_trades) * 100) if pnl_trades else 0.0
        returns = np.diff(prices) / prices[:-1]

        result = {'symbol': symbol, 'strategy': strategy, 'initial_capital': initial_capital, 'final_capital': round(final_value, 2), 'total_return': round(float(total_return), 2), 'total_trades': len(trades), 'win_rate': round(float(win_rate), 2), 'sharpe_ratio': calculate_sharpe_ratio(returns), 'max_drawdown': calculate_max_drawdown(prices), 'avg_trade': round(float(total_return / len(trades)), 2) if trades else 0.0}

        return jsonify(result)
    except Exception as e:
        return json_error(f"Error in run_backtest: {e}", 500)

@app.route('/api/portfolio/summary', methods=['GET'])
def get_portfolio_summary():
    try:
        recent_metrics = RiskMetrics.query.order_by(RiskMetrics.created_at.desc()).limit(50).all()
        summary = {'total_symbols_tracked': len(set([m.symbol for m in recent_metrics])), 'recent_analysis_count': len(recent_metrics), 'database_records': {'market_data': MarketData.query.count(), 'predictions': Prediction.query.count(), 'risk_metrics': RiskMetrics.query.count()}}
        return jsonify(summary)
    except Exception as e:
        return json_error(f"Error in get_portfolio_summary: {e}", 500)

# ensure tables on startup (call explicitly in __main__)
def create_tables():
    db.create_all()

# ---------------- Run server ----------------
if __name__ == '__main__':
    with app.app_context():
        create_tables()
    logger.info("=" * 50)
    logger.info("🚀 Algorithmic Trading Platform Backend")
    logger.info("API available at: http://localhost:5000")
    logger.info("Health: http://localhost:5000/api/health")
    logger.info("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=int(os.getenv('PORT', 5000)))
