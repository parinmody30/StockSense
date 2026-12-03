import yfinance as yf
import logging
import numpy as np

logger = logging.getLogger(__name__)


def get_realtime_price(company: str):
    company = str(company or "").strip().upper()

    if not company:
        raise ValueError("Company symbol cannot be empty.")

    ticker_symbol = f"{company}.NS"

    try:
        stock = yf.Ticker(ticker_symbol)

        # Intraday data for current price and today's range
        intraday = stock.history(
            period="1d",
            interval="1m",
            auto_adjust=False
        )

        if intraday.empty:
            intraday = stock.history(
                period="5d",
                interval="5m",
                auto_adjust=False
            )

        if intraday.empty:
            raise RuntimeError(
                f"No intraday data available for {ticker_symbol}"
            )

        latest = intraday.iloc[-1]

        price = float(latest["Close"])

        if not np.isfinite(price) or price <= 0:
            raise RuntimeError("Invalid realtime price.")

        day_high = float(intraday["High"].max())
        day_low = float(intraday["Low"].min())
        volume = int(intraday["Volume"].sum())

        # Daily data for previous closing price
        daily = stock.history(
            period="5d",
            interval="1d",
            auto_adjust=False
        )

        if daily.empty:
            prev_close = price
        elif len(daily) >= 2:
            prev_close = float(daily["Close"].iloc[-2])
        else:
            prev_close = float(daily["Close"].iloc[-1])

        # 52-week high/low
        yearly = stock.history(
            period="1y",
            interval="1d",
            auto_adjust=False
        )

        if yearly.empty:
            week52_high = price
            week52_low = price
        else:
            week52_high = float(yearly["High"].max())
            week52_low = float(yearly["Low"].min())

        change = price - prev_close

        change_pct = (
            (change / prev_close) * 100
            if prev_close > 0
            else 0.0
        )

        return {
            "price": round(price, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
            "day_high": round(day_high, 2),
            "day_low": round(day_low, 2),
            "prev_close": round(prev_close, 2),
            "volume": volume,
            "week52_high": round(week52_high, 2),
            "week52_low": round(week52_low, 2),
        }

    except Exception as e:
        logger.exception(
            "Realtime price retrieval failed for %s",
            ticker_symbol
        )

        raise RuntimeError(
            f"Realtime data unavailable for {company}: {e}"
        ) from e