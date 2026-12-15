from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from trader.config import TierName, load_limits
from trader.models import (OptionSpec, Position, PortfolioState, Quote, RedTeamReport,
                           Ticket, TierState)
from trader.risk.engine import RiskEngine

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 15, 10, 30, tzinfo=ET)   # a Tuesday, inside the order window


@pytest.fixture
def limits():
    return load_limits()


@pytest.fixture
def engine(limits):
    return RiskEngine(limits)


def tier_state(name: TierName, equity: float, **kw) -> TierState:
    base = dict(name=name, equity=equity, cash=equity, unit_value=1.0,
                peak_unit_value=1.0, prior_close_unit_value=1.0)
    base.update(kw)
    return TierState(**base)


@pytest.fixture
def state():
    return PortfolioState(
        tiers={
            TierName.LOW: tier_state(TierName.LOW, 21000),
            TierName.MEDIUM: tier_state(TierName.MEDIUM, 10500),
            TierName.HIGH: tier_state(TierName.HIGH, 3500),
        },
        regime="benign",
        rollout_phase=2,
    )


def red_team():
    return RedTeamReport(score=6, summary="ok", priced_in="some", bear_case="demand slows",
                         historical_analogs="2018 capex cycle")


def make_ticket(**kw) -> Ticket:
    """A complete MEDIUM stock ticket that passes every rule."""
    base = dict(
        id="T1", tier=TierName.MEDIUM, setup="M1_trend_pullback", symbol="ABC",
        instrument="stock", action="open", side="buy", quantity=10, entry=100.0,
        stop=95.0, target=110.0, sector="Industrials", themes=["industrials"],
        earnings_date=date(2027, 2, 20), created_at=NOW, reference_price=100.0,
        thesis="Backlog growth drives margin expansion.", probability=0.6,
        timeframe=date(2027, 3, 31), counterargument="Orders may be pulled forward.",
        invalidation="Close below 95", entry_trigger="Reclaim of prior-day high",
        time_limit_days=60, size_math="see sizing", red_team=red_team(),
    )
    base.update(kw)
    return Ticket(**base)


def make_option_ticket(**kw) -> Ticket:
    opt = dict(structure="call_debit_spread", expiry=date(2027, 3, 19), dte=94, contracts=1,
               debit_per_contract=65.0, max_loss_per_contract=65.0, net_delta=0.25,
               underlying_price=20.0, open_interest=1500, bid=0.62, ask=0.68, defined_risk=True)
    opt.update(kw.pop("option", {}))
    base = dict(tier=TierName.HIGH, setup="H2_defined_risk_option", symbol="XYZ",
                instrument="debit_spread", quantity=1, entry=0.65, stop=None,
                target=1.30, sector="Technology", themes=["quantum"],
                earnings_date=None, reference_price=20.0,
                option=OptionSpec(**opt))
    base.update(kw)
    return make_ticket(**base)


def quote(symbol="ABC", mid=100.0, ts=NOW) -> Quote:
    return Quote(symbol=symbol, bid=mid - 0.02, ask=mid + 0.02, last=mid, timestamp=ts)


def position(**kw) -> Position:
    base = dict(symbol="OLD", instrument="stock", quantity=10, avg_price=100,
                market_price=100, stop=95, sector="Energy", themes=["energy"])
    base.update(kw)
    return Position(**base)
