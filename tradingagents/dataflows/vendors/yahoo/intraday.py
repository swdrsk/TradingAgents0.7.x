"""Prices from a session in progress, from Yahoo Finance: the latest quote and hourly bars.

Every number here says what time it is from. Yahoo's intraday prices can lag the
market, so the quote also says how old it was when it was read.
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

from tradingagents.dataflows.errors import NoMarketDataError, VendorUnavailableError
from tradingagents.dataflows.session import EXCHANGE, EXCHANGE_TZ, now, settled_date
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.common import price_text, raise_for_empty, yf_retry
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

MAX_HOURLY_DAYS = 10
# A quote older than this is flagged: it may not be the price of the moment.
STALE_MINUTES = 15


def _bars(symbol: str, canonical: str, period: str, interval: str) -> pd.DataFrame:
    """Regular-session bars indexed by their start in New York time, oldest first."""
    data = yf_retry(lambda: yf.Ticker(canonical).history(
        period=period, interval=interval, prepost=False, auto_adjust=False, actions=False,
    ))
    if data is None or data.empty or "Close" not in data.columns:
        raise_for_empty(symbol, canonical, f"{interval} bars")
    index = pd.DatetimeIndex(data.index)
    index = index.tz_localize("UTC") if index.tz is None else index
    data = data.set_axis(index.tz_convert(EXCHANGE_TZ)).sort_index()
    return data.dropna(subset=["Close"])


def last_settled_close(symbol: str, trade_date: str) -> tuple[str, float] | None:
    """The last completed session before an open one: its date and its close."""
    daily = load_ohlcv(symbol, settled_date(trade_date), fill_gaps=False)
    if daily is None or daily.empty:
        return None
    row = daily.iloc[-1]
    return f"{pd.Timestamp(row['Date']):%Y-%m-%d}", float(row["Close"])


def _settled_or_none(symbol: str, trade_date: str) -> tuple[str, float] | None:
    try:
        return last_settled_close(symbol, trade_date)
    except (NoMarketDataError, VendorUnavailableError):
        return None


def _change(price: float, base: float) -> str:
    return f"{(price / base - 1) * 100:+.2f}%"


def get_latest_quote_yfinance(symbol: str, trade_date: str) -> str:
    """The latest price of the session of ``trade_date``, and the session so far."""
    canonical = normalize_symbol(symbol)
    bars = _bars(symbol, canonical, "1d", "1m")
    today = bars[bars.index.strftime("%Y-%m-%d") == trade_date]
    label = symbol.upper() if canonical == symbol else f"{symbol.upper()} (resolved to {canonical})"
    if today.empty:
        latest = bars.index[-1]
        return (
            f"NO_SESSION_PRICE: Yahoo Finance has no trade of {label} on {trade_date} yet; "
            f"its latest bar starts {latest:%Y-%m-%d %H:%M} {EXCHANGE} time. The session may "
            f"not have opened, or the market may be closed today. Do not estimate a price "
            f"for {trade_date}."
        )

    last, read_at = today.iloc[-1], now()
    start = today.index[-1]
    age = max(0, int((read_at - start).total_seconds() // 60))
    price = float(last["Close"])
    opened = float(today.iloc[0]["Open"])
    lines = [
        f"## Latest quote for {label}, session of {trade_date} (in progress)",
        "",
        f"- Latest price: {price_text(price)}, the close of the 1-minute bar starting "
        f"{start:%H:%M} {EXCHANGE} time",
        f"- Read at {read_at:%H:%M} {EXCHANGE} time, {age} minute(s) after that bar began"
        + (". That is old: the session may have ended, trading may be halted, or "
           "Yahoo may be behind. Say so when you cite it" if age > STALE_MINUTES else ""),
        f"- Session so far: open {price_text(opened)} at {today.index[0]:%H:%M}, "
        f"high {price_text(float(today['High'].max()))}, "
        f"low {price_text(float(today['Low'].min()))}, "
        f"volume {int(today['Volume'].sum()):,}",
        f"- Move since the open: {_change(price, opened)}",
    ]
    settled = _settled_or_none(symbol, trade_date)
    if settled:
        day, close = settled
        lines += [
            f"- Last completed session: {day}, close {price_text(close)}",
            f"- Gap at the open: {_change(opened, close)}; "
            f"move since that close: {_change(price, close)}",
        ]
    else:
        lines.append("- Last completed session: its close could not be read; "
                     "no change since the close is given")
    lines += [
        "",
        f"This is a price from a session still in progress, not a closing price. "
        f"Cite it with its time. {trade_date} has no daily bar: the daily tools end "
        f"at the last completed session.",
    ]
    return "\n".join(lines)


def get_intraday_bars_yfinance(symbol: str, trade_date: str, days: int = 5) -> str:
    """Hourly bars of the last ``days`` sessions, up to and including ``trade_date``."""
    canonical = normalize_symbol(symbol)
    days = max(1, min(int(days), MAX_HOURLY_DAYS))
    bars = _bars(symbol, canonical, f"{days}d", "1h")
    bars = bars[bars.index.strftime("%Y-%m-%d") <= trade_date]
    if bars.empty:
        raise NoMarketDataError(symbol, canonical, f"no hourly bars on or before {trade_date}")

    read_at = now()
    label = symbol.upper() if canonical == symbol else f"{symbol.upper()} (resolved to {canonical})"
    lines = [
        f"## Hourly bars for {label}, regular sessions through {trade_date}",
        "",
        f"Times are the start of each bar, in {EXCHANGE} time. Read at "
        f"{read_at:%Y-%m-%d %H:%M} {EXCHANGE} time.",
        "",
        "| Session | Bar starts | Open | High | Low | Close | Volume | |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for start, row in bars.iterrows():
        unfinished = start + pd.Timedelta(hours=1) > read_at
        lines.append(
            f"| {start:%Y-%m-%d} | {start:%H:%M} | {price_text(float(row['Open']))} | "
            f"{price_text(float(row['High']))} | {price_text(float(row['Low']))} | "
            f"{price_text(float(row['Close']))} | {int(row['Volume']):,} | "
            f"{'unfinished' if unfinished else ''} |"
        )
    lines += [
        "",
        "A bar marked unfinished is still trading: its close is the latest price, "
        "not the hour's close. The last bar of a completed session ends at that "
        "session's close.",
    ]
    return "\n".join(lines)
