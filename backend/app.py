
from flask import Flask, request, jsonify, send_from_directory
from services.inference import get_predictions
from services.evaluation import evaluate_company
from flask_cors import CORS
import yfinance as yf
import os
import logging
import pandas as pd

app = Flask(__name__)
CORS(app)
app.json.sort_keys = False  # keep forecast horizons in 1, 5, 10, 30 order

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FRONTEND_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "frontend")
)

SUPPORTED_STOCKS = {
    "RELIANCE", "TCS", "INFY", "HDFCBANK",
    "ICICIBANK", "SBIN", "ITC", "LT",
    "TATAMOTORS", "BHARTIARTL", "AXISBANK",
    "KOTAKBANK", "HINDUNILVR", "BAJFINANCE",
    "MARUTI", "SUNPHARMA", "WIPRO", "ONGC",
    "NTPC", "POWERGRID"
}


def validate_company(company):
    if not company:
        return None

    company = str(company).strip().upper()
    return company if company in SUPPORTED_STOCKS else None


def get_yahoo_ticker(company):
    return f"{company}.NS"


@app.route("/")
def serve_frontend():
    if not os.path.exists(os.path.join(FRONTEND_PATH, "index.html")):
        return jsonify({"error": "Frontend index.html not found"}), 404

    return send_from_directory(FRONTEND_PATH, "index.html")


# =========================
# REALTIME PRICE
# =========================

def get_realtime_price(company):
    company = validate_company(company)

    if not company:
        return None

    try:
        ticker_symbol = get_yahoo_ticker(company)
        stock = yf.Ticker(ticker_symbol)

        intraday = stock.history(period="1d", interval="1m")

        if intraday.empty:
            intraday = stock.history(period="5d", interval="5m")

        if intraday.empty:
            return None

        latest = intraday.iloc[-1]
        price = float(latest["Close"])

        if price <= 0:
            return None

        day_high = float(intraday["High"].max())
        day_low = float(intraday["Low"].min())
        volume = int(intraday["Volume"].sum())

        daily = stock.history(period="5d", interval="1d")

        if len(daily) >= 2:
            prev_close = float(daily["Close"].iloc[-2])
        elif len(daily) == 1:
            prev_close = float(daily["Close"].iloc[-1])
        else:
            prev_close = price

        yearly = stock.history(period="1y", interval="1d")

        if not yearly.empty:
            week52_high = float(yearly["High"].max())
            week52_low = float(yearly["Low"].min())
        else:
            week52_high = price
            week52_low = price

        change = price - prev_close
        pct_change = (change / prev_close * 100) if prev_close else 0

        return {
            "company": company,
            "ticker": ticker_symbol,
            "price": round(price, 2),
            "change": round(change, 2),
            "change_pct": round(pct_change, 2),
            "day_high": round(day_high, 2),
            "day_low": round(day_low, 2),
            "volume": volume,
            "prev_close": round(prev_close, 2),
            "week52_high": round(week52_high, 2),
            "week52_low": round(week52_low, 2),
        }

    except Exception:
        logger.exception("Realtime price error for %s", company)
        return None


@app.route("/api/realtime", methods=["GET"])
def realtime():
    company = validate_company(request.args.get("company"))

    if not company:
        return jsonify({
            "success": False,
            "error": "Invalid or unsupported company"
        }), 400

    data = get_realtime_price(company)

    if not data:
        return jsonify({
            "success": False,
            "error": "Realtime market data unavailable"
        }), 503

    return jsonify({"success": True, "data": data})


@app.route("/api/stocks", methods=["GET"])
def stocks():
    return jsonify({"stocks": sorted(SUPPORTED_STOCKS)})


# =========================
# HISTORY API
# =========================

@app.route("/api/history", methods=["GET"])
def history():
    company = validate_company(request.args.get("company"))

    if not company:
        return jsonify({
            "success": False,
            "error": "Invalid or unsupported company",
            "history": {}
        }), 400

    period = request.args.get("period", "3mo")
    allowed_periods = {"1mo", "3mo", "6mo", "1y"}
    if period not in allowed_periods:
        period = "3mo"

    try:
        df = yf.download(
            get_yahoo_ticker(company),
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )

        if df.empty:
            return jsonify({
                "success": False,
                "history": {}
            }), 503

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.reset_index()
        history_data = {}

        for _, row in df.iterrows():
            date_string = str(row["Date"])[:10]
            close_value = row["Close"]

            if pd.isna(close_value):
                continue

            history_data[date_string] = {
                "Close": round(float(close_value), 2)
            }

        return jsonify({
            "success": True,
            "company": company,
            "history": history_data
        })

    except Exception:
        logger.exception("History error for %s", company)
        return jsonify({
            "success": False,
            "history": {},
            "error": "Unable to fetch historical data"
        }), 500


# =========================
# EVALUATION API
# =========================

@app.route("/api/evaluate", methods=["GET"])
def evaluate():
    company = validate_company(request.args.get("company"))

    if not company:
        return jsonify({
            "success": False,
            "error": "Invalid or unsupported company"
        }), 400

    try:
        metrics = evaluate_company(company)

        return jsonify({
            "success": True,
            "company": company,
            "eval_metrics": metrics
        })

    except Exception as e:
        logger.exception("Evaluation failed for %s", company)

        return jsonify({
            "success": False,
            "company": company,
            "error": str(e)
        }), 500


# =========================
# PREDICTION API
# =========================

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Invalid JSON request"
            }), 400

        company = validate_company(data.get("company"))

        if not company:
            return jsonify({
                "success": False,
                "error": "Invalid or unsupported company"
            }), 400

        live_data = get_realtime_price(company)

        if not live_data:
            return jsonify({
                "success": False,
                "error": "Realtime market data unavailable"
            }), 503

        predictions = get_predictions(company)

        if not isinstance(predictions, dict) or not predictions:
            return jsonify({
                "success": False,
                "error": "ML model returned invalid predictions"
            }), 500

        # Real historical held-out evaluation.
        metrics = evaluate_company(company)

        return jsonify({
            "success": True,
            "company": company,
            "ticker": get_yahoo_ticker(company),
            "realtime": live_data,
            "predictions": predictions,
            "eval_metrics": metrics
        }), 200

    except Exception as e:
        logger.exception("Prediction API error")

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "service": "StockSense API"
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
