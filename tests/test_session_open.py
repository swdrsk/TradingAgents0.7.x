"""A run made while the trade date's session is open (``session_open``).

The day has no close yet. The daily tools must stop at the last completed
session, so no average or RSI is computed over the unfinished candle Yahoo
publishes during market hours; the day so far comes from tools that say what
time their numbers are from; and a run without the setting is unchanged.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest import mock

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import tradingagents.agents.analysts.market_analyst as market_analyst
import tradingagents.agents.analysts.news_analyst as news_analyst
import tradingagents.dataflows.session as session
import tradingagents.dataflows.vendors.yahoo.intraday as intraday
import tradingagents.dataflows.vendors.yahoo.news as ynews
from tradingagents.agents import tools
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.graph.analyst_execution import ANALYST_NODE_SPECS
from tradingagents.graph.trading_graph import TradingAgentsGraph

TODAY = "2026-12-08"       # a Tuesday
LAST_SESSION = "2026-12-07"
NY = session.EXCHANGE_TZ
OPEN = {"session_open": True}


def _ny(hour: int, minute: int, day: str = TODAY) -> datetime:
    return datetime.fromisoformat(f"{day}T{hour:02d}:{minute:02d}:00").replace(tzinfo=NY)


@pytest.fixture
def at_1041(monkeypatch):
    monkeypatch.setattr(session, "now", lambda: _ny(10, 41))
    monkeypatch.setattr(intraday, "now", lambda: _ny(10, 41))


class _State(MessagesState):
    trade_date: str
    company_of_interest: str


def _call(tool, args, trade_date=TODAY):
    """The arguments the vendor receives when the tool is called inside a run."""
    graph = StateGraph(_State)
    graph.add_node("tools", ToolNode([tool]))
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    with mock.patch.object(tools, "route_to_vendor", return_value="ok") as routed, \
            mock.patch.object(tools, "build_verified_market_snapshot", return_value="ok") as snapshot:
        out = graph.compile().invoke({
            "messages": [AIMessage("", tool_calls=[{"name": tool.name, "args": args, "id": "1"}])],
            "trade_date": trade_date,
            "company_of_interest": "SPY",
        })
    called = routed if routed.called else snapshot
    return (called.call_args.args if called.called else None), out["messages"][-1].content


# --- the setting -------------------------------------------------------------

@pytest.mark.unit
def test_a_run_is_not_in_session_unless_it_says_so():
    assert session.session_open() is False
    assert session.settled_date(TODAY) == TODAY
    assert session.session_context(TODAY) == ""


@pytest.mark.unit
def test_the_environment_can_mark_a_run_as_in_session(monkeypatch):
    import tradingagents.default_config as default_config

    monkeypatch.setenv("TRADINGAGENTS_SESSION_OPEN", "true")
    assert default_config.build_default_config()["session_open"] is True


@pytest.mark.unit
def test_daily_bars_end_the_day_before_an_open_session():
    with run_config(OPEN):
        assert session.settled_date(TODAY) == LAST_SESSION
        assert session.settled_date("") == ""
        assert session.settled_date("not a date") == "not a date"


# --- the daily tools ---------------------------------------------------------

@pytest.mark.unit
def test_the_daily_tools_do_not_serve_the_unfinished_day():
    with run_config(OPEN):
        prices, _ = _call(tools.get_stock_data, {"start_date": "2026-11-01", "end_date": TODAY})
        indicator, _ = _call(tools.get_indicators, {"indicator": "rsi", "curr_date": TODAY})
        snapshot, _ = _call(tools.get_verified_market_snapshot, {"curr_date": TODAY})
    assert prices == ("get_stock_data", "SPY", "2026-11-01", LAST_SESSION)
    assert indicator[:4] == ("get_indicators", "SPY", "rsi", LAST_SESSION)
    assert snapshot[:2] == ("SPY", LAST_SESSION)


@pytest.mark.unit
def test_the_daily_tools_serve_the_trade_date_in_an_ordinary_run():
    prices, _ = _call(tools.get_stock_data, {"start_date": "2026-11-01", "end_date": TODAY})
    snapshot, _ = _call(tools.get_verified_market_snapshot, {"curr_date": TODAY})
    assert prices == ("get_stock_data", "SPY", "2026-11-01", TODAY)
    assert snapshot[:2] == ("SPY", TODAY)


@pytest.mark.unit
def test_news_reaches_today_in_an_open_session():
    with run_config(OPEN):
        news, _ = _call(tools.get_news, {"start_date": "2026-12-01", "end_date": TODAY})
    assert news == ("get_news", "SPY", "2026-12-01", TODAY)


# --- the session tools -------------------------------------------------------

@pytest.mark.unit
@pytest.mark.parametrize("tool", [tools.get_latest_quote, tools.get_intraday_bars], ids=lambda t: t.name)
def test_the_session_tools_hide_the_instrument_and_the_date_from_the_model(tool):
    properties = tool.tool_call_schema.model_json_schema()["properties"]
    assert not {"symbol", "ticker", "trade_date"} & set(properties)


@pytest.mark.unit
def test_a_live_price_is_refused_to_a_run_that_is_not_in_session(at_1041):
    args, said = _call(tools.get_latest_quote, {})
    assert args is None
    assert said.startswith("NOT_AVAILABLE") and "do not estimate" in said


@pytest.mark.unit
def test_a_live_price_is_refused_to_a_run_dated_to_another_day(at_1041):
    """Today's price read into a run dated earlier would be the future."""
    with run_config(OPEN):
        args, said = _call(tools.get_intraday_bars, {"days": 3}, trade_date=LAST_SESSION)
    assert args is None
    assert LAST_SESSION in said and TODAY in said


@pytest.mark.unit
def test_the_session_tools_reach_the_vendor_in_an_open_session(at_1041):
    with run_config(OPEN):
        quote, _ = _call(tools.get_latest_quote, {})
        bars, _ = _call(tools.get_intraday_bars, {"days": 3})
    assert quote == ("get_latest_quote", "SPY", TODAY)
    assert bars == ("get_intraday_bars", "SPY", TODAY, 3)


# --- Yahoo: the quote and the hourly bars ------------------------------------

def _frame(rows):
    """Bars as yfinance returns them: indexed by their start, in the exchange's time."""
    index = pd.DatetimeIndex([start for start, *_ in rows])
    return pd.DataFrame(
        [values for _, *values in rows], index=index,
        columns=["Open", "High", "Low", "Close", "Volume"],
    )


def _yahoo(monkeypatch, frames, daily=(LAST_SESSION, 724.36)):
    """Serve ``frames[interval]`` for Ticker.history, and ``daily`` as the last close."""
    asked = []

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            asked.append(kwargs)
            return frames[kwargs["interval"]]

    def load(symbol, as_of_date, fill_gaps=True):
        asked.append({"daily_as_of": as_of_date})
        if daily is None:
            raise NoMarketDataError(symbol, symbol, "no price rows")
        return pd.DataFrame({"Date": [pd.Timestamp(daily[0])], "Close": [daily[1]]})

    monkeypatch.setattr(intraday.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(intraday, "load_ohlcv", load)
    return asked


MINUTES = _frame([
    (_ny(9, 30), 722.10, 722.40, 721.90, 722.30, 1_000_000),
    (_ny(9, 31), 722.30, 723.00, 722.20, 722.80, 400_000),
    (_ny(10, 39), 720.90, 721.00, 719.80, 720.60, 250_000),
])


@pytest.mark.unit
def test_the_quote_says_what_time_its_price_is_from(monkeypatch, at_1041):
    asked = _yahoo(monkeypatch, {"1m": MINUTES})
    with run_config(OPEN):
        text = intraday.get_latest_quote_yfinance("SPY", TODAY)

    assert "Latest price: 720.60" in text and "starting 10:39 New York time" in text
    assert "Read at 10:41 New York time, 2 minute(s) after" in text
    assert "open 722.10 at 09:30, high 723.00, low 719.80, volume 1,650,000" in text
    assert f"Last completed session: {LAST_SESSION}, close 724.36" in text
    assert "Gap at the open: -0.31%" in text and "move since that close: -0.52%" in text
    assert "not a closing price" in text
    # The close it compares with is read as of the day before, never today's candle.
    assert {"daily_as_of": LAST_SESSION} in asked
    assert asked[0]["prepost"] is False


@pytest.mark.unit
def test_an_old_quote_says_it_is_old(monkeypatch):
    """After the close, or when Yahoo lags, the last bar is not the price of the moment."""
    monkeypatch.setattr(intraday, "now", lambda: _ny(11, 30))
    _yahoo(monkeypatch, {"1m": MINUTES})
    with run_config(OPEN):
        late = intraday.get_latest_quote_yfinance("SPY", TODAY)
    monkeypatch.setattr(intraday, "now", lambda: _ny(10, 41))
    with run_config(OPEN):
        fresh = intraday.get_latest_quote_yfinance("SPY", TODAY)
    assert "51 minute(s) after that bar began. That is old" in late
    assert "That is old" not in fresh


@pytest.mark.unit
def test_a_quote_without_a_trade_today_gives_no_price(monkeypatch, at_1041):
    """Before the open or on a holiday, Yahoo's latest bars are the session before."""
    yesterday = _frame([(_ny(15, 59, LAST_SESSION), 724.0, 724.5, 723.9, 724.36, 900_000)])
    _yahoo(monkeypatch, {"1m": yesterday})
    with run_config(OPEN):
        text = intraday.get_latest_quote_yfinance("SPY", TODAY)
    assert text.startswith("NO_SESSION_PRICE")
    assert "724.36" not in text and "Do not estimate" in text


@pytest.mark.unit
def test_a_quote_stands_without_the_last_close(monkeypatch, at_1041):
    _yahoo(monkeypatch, {"1m": MINUTES}, daily=None)
    with run_config(OPEN):
        text = intraday.get_latest_quote_yfinance("SPY", TODAY)
    assert "Latest price: 720.60" in text
    assert "its close could not be read" in text and "Gap at the open" not in text


@pytest.mark.unit
def test_hourly_bars_mark_the_one_still_trading(monkeypatch, at_1041):
    hours = _frame([
        (_ny(14, 30, LAST_SESSION), 723.0, 724.0, 722.5, 723.8, 5_000_000),
        (_ny(15, 30, LAST_SESSION), 723.8, 724.6, 723.5, 724.36, 6_000_000),
        (_ny(9, 30), 722.1, 723.0, 720.5, 721.0, 7_000_000),
        (_ny(10, 30), 721.0, 721.2, 719.8, 720.6, 1_500_000),
    ])
    asked = _yahoo(monkeypatch, {"1h": hours})
    with run_config(OPEN):
        text = intraday.get_intraday_bars_yfinance("SPY", TODAY, days=99)

    assert asked[0]["period"] == "10d"  # more than the most it serves is cut to that
    rows = [line for line in text.splitlines() if line.startswith("| 2026")]
    assert len(rows) == 4
    assert [("unfinished" in row) for row in rows] == [False, False, False, True]
    assert rows[1].startswith(f"| {LAST_SESSION} | 15:30 | 723.80 | 724.60 | 723.50 | 724.36 |")
    assert "Read at 2026-12-08 10:41 New York time" in text


@pytest.mark.unit
def test_hourly_bars_stop_at_the_trade_date(monkeypatch, at_1041):
    hours = _frame([
        (_ny(15, 30, LAST_SESSION), 723.8, 724.6, 723.5, 724.36, 6_000_000),
        (_ny(9, 30, "2026-12-09"), 730.0, 731.0, 729.0, 730.5, 7_000_000),
    ])
    _yahoo(monkeypatch, {"1h": hours})
    with run_config(OPEN):
        text = intraday.get_intraday_bars_yfinance("SPY", LAST_SESSION)
    assert "2026-12-09" not in text.split("Read at")[0] and "730" not in text


@pytest.mark.unit
def test_bars_yahoo_reports_in_utc_are_read_in_new_york_time(monkeypatch, at_1041):
    utc = MINUTES.set_axis(MINUTES.index.tz_convert(UTC).tz_localize(None))
    _yahoo(monkeypatch, {"1m": utc})
    with run_config(OPEN):
        text = intraday.get_latest_quote_yfinance("SPY", TODAY)
    assert "starting 10:39 New York time" in text


# --- news --------------------------------------------------------------------

ARTICLES = [
    {"title": "Older", "summary": "", "publisher": "A", "link": "",
     "pub_date": datetime(2026, 12, 7, 15, 0, tzinfo=UTC)},
    {"title": "Undated", "summary": "", "publisher": "B", "link": "", "pub_date": None},
    {"title": "Before the open", "summary": "s", "publisher": "C", "link": "",
     "pub_date": datetime(2026, 12, 8, 13, 5, tzinfo=UTC)},
]


@pytest.mark.unit
def test_news_in_an_open_session_is_newest_first_with_its_time():
    with run_config(OPEN):
        text = ynews._format_articles(ARTICLES)
    assert text.index("Before the open") < text.index("Older") < text.index("Undated")
    assert "Published: 2026-12-08 08:05 New York time" in text
    assert "Published: 2026-12-07 10:00 New York time" in text
    assert "Published: time unknown" in text


@pytest.mark.unit
def test_news_in_an_ordinary_run_is_written_as_before():
    text = ynews._format_articles(ARTICLES)
    assert "Published:" not in text
    assert text.index("Older") < text.index("Undated") < text.index("Before the open")


# --- what the agents are told ------------------------------------------------

class _Reply:
    tool_calls = []
    content = "report"


class _LLM:
    """Records the tools it is bound to and the prompt it is sent."""

    def __init__(self):
        self.bound, self.prompt = None, None

    def bind_tools(self, bound):
        self.bound = [t.name for t in bound]
        return self

    def __call__(self, prompt_value):
        self.prompt = "\n".join(str(m.content) for m in prompt_value.to_messages())
        return _Reply()


def _run_analyst(create):
    llm = _LLM()
    create(llm)({"trade_date": TODAY, "company_of_interest": "SPY", "messages": [("human", "SPY")]})
    return llm


@pytest.mark.unit
def test_the_market_analyst_is_offered_the_session_tools_only_in_an_open_session():
    ordinary = _run_analyst(market_analyst.create_market_analyst)
    with run_config(OPEN):
        in_session = _run_analyst(market_analyst.create_market_analyst)

    assert ordinary.bound == ["get_stock_data", "get_indicators", "get_verified_market_snapshot"]
    assert "get_latest_quote" not in ordinary.prompt and "Since the last close" not in ordinary.prompt
    assert in_session.bound == [*ordinary.bound, "get_latest_quote", "get_intraday_bars"]
    assert "Since the last close" in in_session.prompt
    assert "get_latest_quote, get_intraday_bars" in in_session.prompt


@pytest.mark.unit
def test_the_tool_node_can_run_every_tool_the_market_analyst_may_be_offered():
    held = {t.name for t in ANALYST_NODE_SPECS["market"].tools}
    assert {t.name for t in market_analyst.TOOLS + market_analyst.SESSION_TOOLS} <= held


@pytest.mark.unit
def test_the_news_analyst_is_asked_what_came_after_the_close_only_in_an_open_session():
    ordinary = _run_analyst(news_analyst.create_news_analyst)
    with run_config(OPEN):
        in_session = _run_analyst(news_analyst.create_news_analyst)
    assert "Since the last close" not in ordinary.prompt
    assert "Since the last close" in in_session.prompt


def _graph(config):
    graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
    graph.config = config
    return graph


@pytest.mark.unit
def test_every_agent_is_told_the_day_is_unfinished(monkeypatch):
    import tradingagents.graph.trading_graph as trading_graph

    monkeypatch.setattr(trading_graph, "resolve_instrument_identity", lambda ticker: {})
    monkeypatch.setattr(trading_graph, "last_settled_close", lambda ticker, day: (LAST_SESSION, 724.36))

    ordinary = _graph({}).resolve_instrument_context("SPY", "stock", TODAY)
    in_session = _graph(OPEN).resolve_instrument_context("SPY", "stock", TODAY)

    assert in_session.startswith(ordinary) and "session" not in ordinary
    told = in_session[len(ordinary):]
    assert f"the regular session of {TODAY} is open" in told
    assert f"{LAST_SESSION} (close 724.36)" in told
    assert "never present such a price as a close" in told


@pytest.mark.unit
def test_the_agents_are_told_even_when_the_last_close_cannot_be_read(monkeypatch):
    import tradingagents.graph.trading_graph as trading_graph

    def unreadable(ticker, day):
        raise NoMarketDataError(ticker, ticker, "no price rows")

    monkeypatch.setattr(trading_graph, "resolve_instrument_identity", lambda ticker: {})
    monkeypatch.setattr(trading_graph, "last_settled_close", unreadable)
    told = _graph(OPEN).resolve_instrument_context("SPY", "stock", TODAY)
    assert f"the regular session of {TODAY} is open" in told and "(close" not in told
