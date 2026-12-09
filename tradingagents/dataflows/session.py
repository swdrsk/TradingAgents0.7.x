"""A run made while the trade date's regular session is still open.

A run is normally dated to a session that has closed, and every dated path
serves data up to that close. With ``session_open`` set, the trade date is today
and its session is in progress: the day has no daily bar yet, so the daily tools
stop one day earlier, and what has happened since the last close comes from
tools that say what time their numbers are from. Times are New York's, so this
is for US listings.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from tradingagents.dataflows.config import get_config

EXCHANGE_TZ = ZoneInfo("America/New_York")
EXCHANGE = "New York"


def session_open() -> bool:
    """Whether this run is made during the trade date's session."""
    return bool(get_config().get("session_open"))


def now() -> datetime:
    """The present, in New York."""
    return datetime.now(UTC).astimezone(EXCHANGE_TZ)


def settled_date(trade_date: str) -> str:
    """The latest date a daily bar is served for: the day before an open session.

    Yahoo publishes a daily candle for a session in progress whose close is the
    price of the moment; an average or an RSI computed over it is not the day's.
    """
    if not trade_date or not session_open():
        return trade_date
    try:
        day = datetime.strptime(trade_date, "%Y-%m-%d")
    except ValueError:
        return trade_date
    return f"{day - timedelta(days=1):%Y-%m-%d}"


def not_this_session(trade_date: str) -> str | None:
    """Why a live price cannot be served to this run, or None when it can.

    A live price is the present's. A run that is not marked as in session, or is
    dated to another day, would read it as that day's, which is the future.
    """
    if not session_open():
        return "this run is not marked as made during an open session (session_open)"
    today = f"{now():%Y-%m-%d}"
    if trade_date and trade_date != today:
        return f"the run is dated {trade_date}, and today in {EXCHANGE} is {today}"
    return None


def stamp(moment: datetime | None) -> str:
    """A moment as New York reads it, to the minute."""
    if moment is None:
        return "time unknown"
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return f"{moment.astimezone(EXCHANGE_TZ):%Y-%m-%d %H:%M} {EXCHANGE} time"


def session_context(trade_date: str, last_close: tuple[str, str] | None = None) -> str:
    """What every agent is told about a run made during the session, else nothing.

    ``last_close`` is the last completed session's date and closing price, when
    they could be read.
    """
    if not session_open():
        return ""
    settled = (
        f"the last completed session, {last_close[0]} (close {last_close[1]})"
        if last_close else "the last completed session"
    )
    return (
        f" This run is made while the regular session of {trade_date} is open. "
        f"{trade_date} has no closing price and no daily bar yet: daily prices, "
        f"indicators and the verified snapshot end at {settled}, by design. "
        f"Anything about {trade_date} itself (the open, the move so far, the latest "
        f"price) comes only from the latest quote and the hourly bars, each with the "
        f"time it is from; never present such a price as a close, and say what time "
        f"it is from whenever you cite one. News carries its publication time, so "
        f"what was published after the last close can be told from what the last "
        f"close already reflects."
    )
