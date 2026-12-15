from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from conftest import ET, tier_state
from trader.allocation import allocate_contribution, full_rebalance
from trader.config import TierName
from trader.low import (FULL, REDUCED, Holding, LowState, clear_derisk, contribution_plan,
                        evaluate_trend, is_last_weekday_of_month, plan_to_tickets, run_daily,
                        target_weights, trend_plan)
from trader.models import PortfolioState, Quote, TierStatus
from trader.regime import (RegimeInputError, compute_regime, efficiency_ratio, regime_from_store)
from trader.risk.engine import RiskEngine

ASOF = date(2026, 12, 11)


def series(values, end=ASOF):
    idx = pd.bdate_range(end=end, periods=len(values))
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def trend_up(n=300, start=100, step=0.3):
    return series([start + step * i for i in range(n)])


def flat(n, v):
    return series([v] * n)


def regime(limits, close=None, vix=15, vix3m=18, credit=None, **kw):
    close = close if close is not None else trend_up()
    credit = credit if credit is not None else trend_up(n=150, start=1, step=0.001)
    return compute_regime(limits, ASOF, close, flat(5, vix), flat(5, vix3m), credit, **kw)


# ------------------------------------------------------------ regime
def test_benign_regime(limits):
    r = regime(limits)
    assert r.regime == "benign" and r.multiplier == 1.0
    assert {c.name: c.label for c in r.components} == {"trend": "benign", "chop": "benign",
                                                       "vol": "benign", "credit": "benign"}


def test_downtrend_is_hostile(limits):
    r = regime(limits, close=trend_up(step=-0.2, start=200))
    assert r.regime == "hostile" and r.multiplier == 0.25


def test_above_falling_sma_is_caution(limits):
    # long decline, then a sharp rally above the (still falling) 200d SMA
    vals = [200 - 0.3 * i for i in range(280)] + [130 + 4 * i for i in range(20)]
    r = regime(limits, close=series(vals))
    assert next(c for c in r.components if c.name == "trend").label == "caution"


def test_chop_detection(limits):
    up = trend_up()
    vals = list(up.iloc[:-15]) + [up.iloc[-16] + (1 if i % 2 else -1) for i in range(15)]
    assert efficiency_ratio(series(vals), 14) < 0.15
    assert next(c for c in regime(limits, close=series(vals)).components if c.name == "chop").label == "hostile"


@pytest.mark.parametrize("vix,vix3m,label", [
    (15, 18, "benign"), (19, 19.5, "caution"), (22, 25, "caution"),
    (29, 30, "hostile"), (20, 19, "hostile"),
])
def test_vol_component(limits, vix, vix3m, label):
    r = regime(limits, vix=vix, vix3m=vix3m)
    assert next(c for c in r.components if c.name == "vol").label == label


def test_credit_hyg_ief_and_hy_oas(limits):
    falling = trend_up(n=150, start=1.2, step=-0.001)
    assert regime(limits, credit=falling).regime == "hostile"
    oas = limits.model_copy(update={"regime": limits.regime.model_copy(update={"credit_source": "hy_oas"})})
    widening = trend_up(n=150, start=3, step=0.01)
    assert regime(oas, credit=widening).regime == "hostile"
    assert regime(oas, credit=trend_up(n=150, start=5, step=-0.01)).regime == "benign"


def test_worst_component_wins(limits):
    assert regime(limits, vix=22, vix3m=25).regime == "caution"
    assert regime(limits, vix=22, vix3m=25, credit=trend_up(n=150, start=1.2, step=-0.001)).regime == "hostile"


def test_curve_context_does_not_change_regime(limits):
    r = regime(limits, curve=flat(5, -0.4))
    assert r.context["curve_shape"] == "inverted" and r.regime == "benign"


def test_regime_fails_closed_on_missing_or_stale_inputs(limits):
    with pytest.raises(RegimeInputError, match="need"):
        regime(limits, close=trend_up(n=100))
    stale = series([15] * 5, end=date(2026, 11, 20))
    with pytest.raises(RegimeInputError, match="days before"):
        compute_regime(limits, ASOF, trend_up(), stale, flat(5, 18), trend_up(n=150, start=1, step=0.001))


def test_regime_from_store_requires_fresh_data(limits):
    from trader.data.config import load_data_config
    from trader.data.pipeline import StaleData
    from trader.data.store import Store
    store = Store(":memory:")
    with pytest.raises(StaleData):
        regime_from_store(store, load_data_config(), limits, datetime(2026, 12, 14, 18, tzinfo=ET))


def test_regime_from_store_end_to_end(limits):
    from trader.data.config import load_data_config
    from trader.data.store import Store
    store = Store(":memory:")
    def bars(s):
        return pd.DataFrame({"date": s.index, "open": s, "high": s, "low": s, "close": s,
                             "volume": 1e6, "close_adj": s}).reset_index(drop=True)
    store.upsert_prices("SPY", bars(trend_up()), "csv")
    store.upsert_prices("HYG", bars(trend_up(n=300, start=80, step=0.01)), "csv")
    store.upsert_prices("IEF", bars(flat(300, 95)), "csv")
    for sid, v in (("VIXCLS", 15), ("VXVCLS", 18), ("T10Y2Y", 0.5)):
        s = flat(5, v)
        store.upsert_series("fred", sid, pd.DataFrame({"date": s.index, "value": s.values}))
    r = regime_from_store(store, load_data_config(), limits, datetime(2026, 12, 14, 18, tzinfo=ET))
    assert r.regime == "benign" and r.context["curve_10y2y"] == 0.5


# ------------------------------------------------------------ LOW trend filter
EQ = ["VTI", "RSP", "VXUS"]


def closes_with(last_dev: dict[str, float], n=260):
    """Flat at 100 for n-1 days, then a final close at 100 x (1 + dev); SMA200 ~ 100."""
    out = {}
    for s in ["VTI", "RSP", "VXUS", "IEF", "SCHZ", "SCHP", "GLDM", "DBMF", "SGOV"]:
        dev = last_dev.get(s, 0.0)
        out[s] = series([100.0] * (n - 1) + [100.0 * (1 + dev)])
    return out


def test_month_end_band_and_hysteresis(limits):
    c = closes_with({"VTI": -0.02, "RSP": 0.005, "VXUS": 0.02})
    st, ch = evaluate_trend(limits, {"VTI": FULL, "RSP": FULL, "VXUS": REDUCED}, c, ASOF, month_end=True)
    assert st == {"VTI": REDUCED, "RSP": FULL, "VXUS": FULL}      # RSP inside band: unchanged
    assert {x.symbol for x in ch} == {"VTI", "VXUS"}


def test_mid_month_only_emergency_cut_never_restore(limits):
    c = closes_with({"VTI": -0.09, "RSP": -0.05, "VXUS": 0.05})
    st, _ = evaluate_trend(limits, {"VTI": FULL, "RSP": FULL, "VXUS": REDUCED}, c, ASOF, month_end=False)
    assert st == {"VTI": REDUCED, "RSP": FULL, "VXUS": REDUCED}


def test_first_evaluation_inside_band_starts_reduced(limits):
    st, _ = evaluate_trend(limits, {}, closes_with({}), ASOF, month_end=True)
    assert set(st.values()) == {REDUCED}


def test_trend_needs_full_history(limits):
    with pytest.raises(ValueError, match="need 200"):
        evaluate_trend(limits, {}, closes_with({}, n=150), ASOF, month_end=True)


def test_target_weights(limits):
    full = target_weights(limits, LowState({s: FULL for s in EQ}))
    assert full["VTI"] == 0.20 and full["SGOV"] == pytest.approx(0.05)
    half = target_weights(limits, LowState({"VTI": REDUCED, "RSP": FULL, "VXUS": FULL}))
    assert half["VTI"] == 0.10 and half["SGOV"] == pytest.approx(0.15)
    dr = target_weights(limits, LowState({s: FULL for s in EQ}, derisk=True))
    assert dr["VTI"] == 0.10 and dr["RSP"] == 0.05 and dr["VXUS"] == 0.075
    assert dr["SGOV"] == pytest.approx(0.05 + 0.225) and sum(dr.values()) == pytest.approx(1.0)


def test_is_last_weekday_of_month():
    assert is_last_weekday_of_month(date(2026, 12, 31))
    assert is_last_weekday_of_month(date(2027, 1, 29))      # Friday; 30-31 is a weekend
    assert not is_last_weekday_of_month(date(2026, 12, 30))


# ------------------------------------------------------------ LOW plans
PRICES = {"VTI": 300.0, "RSP": 180.0, "VXUS": 65.0, "IEF": 95.0, "SCHZ": 23.0, "SCHP": 26.0,
          "GLDM": 55.0, "DBMF": 28.0, "SGOV": 100.5}


def test_initial_contribution_builds_allocation_and_keeps_cash_floor(limits):
    st = LowState({s: FULL for s in EQ})
    p = contribution_plan(limits, st, {}, PRICES, 21000.0)
    assert all(o.side == "buy" for o in p.orders)
    spent = sum(o.value for o in p.orders)
    assert spent <= 21000
    for s, w in target_weights(limits, st).items():
        assert p.weights_after[s] == pytest.approx(w, abs=0.02)
    cash_like = p.cash_after + p.weights_after["SGOV"] * p.equity
    assert cash_like >= 0.05 * 21000


def test_contribution_goes_to_most_underweight_first(limits):
    st = LowState({s: FULL for s in EQ})
    base = contribution_plan(limits, st, {}, PRICES, 21000.0)
    holdings = {o.symbol: Holding(o.shares, PRICES[o.symbol], PRICES[o.symbol]) for o in base.orders}
    holdings["GLDM"] = Holding(0, 55.0, 55.0)          # gold sleeve now empty
    p = contribution_plan(limits, st, holdings, PRICES, 1000.0 + base.cash_after)
    assert p.orders[0].symbol == "GLDM" and all(o.side == "buy" for o in p.orders)


def test_trend_reduction_sells_equity_into_sgov_with_tax_flag(limits):
    st = LowState({"VTI": FULL, "RSP": FULL, "VXUS": FULL})
    base = contribution_plan(limits, st, {}, PRICES, 21000.0)
    holdings = {o.symbol: Holding(o.shares, PRICES[o.symbol], PRICES[o.symbol] * 0.8) for o in base.orders}
    new = LowState({"VTI": REDUCED, "RSP": FULL, "VXUS": FULL})
    from trader.low import TrendChange
    p = trend_plan(limits, new, [TrendChange("VTI", FULL, REDUCED, "test")], holdings, PRICES, base.cash_after)
    sells = [o for o in p.orders if o.side == "sell"]
    buys = [o for o in p.orders if o.side == "buy"]
    assert [o.symbol for o in sells] == ["VTI"] and [o.symbol for o in buys] == ["SGOV"]
    assert p.weights_after["VTI"] == pytest.approx(0.10, abs=0.015)
    assert p.tax_flags and "VTI" in p.tax_flags[0] and sells[0].est_gain > 0


def test_run_daily_drawdown_triggers_derisk_and_alert(limits):
    c = closes_with({s: 0.03 for s in EQ})
    st = LowState({s: FULL for s in EQ})
    base = contribution_plan(limits, st, {}, {s: float(c[s].iloc[-1]) for s in c}, 21000.0)
    holdings = {o.symbol: Holding(o.shares, o.price, o.price) for o in base.orders}
    d = run_daily(limits, ASOF, st, c, holdings, base.cash_after, drawdown=0.11, month_end=False,
                  quarter_end=False)
    assert d.state.derisk and d.state.derisk_since == ASOF
    assert any("drawdown" in a for a in d.alerts)
    plan = d.plans[0]
    assert plan.mode == "derisk" and {o.symbol for o in plan.orders if o.side == "sell"} == set(EQ)


def test_clear_derisk_needs_approval_and_trends(limits):
    st = LowState({"VTI": FULL, "RSP": REDUCED, "VXUS": FULL}, derisk=True, derisk_since=ASOF)
    with pytest.raises(PermissionError):
        clear_derisk(limits, st, approved_by_human=False)
    with pytest.raises(ValueError, match="RSP"):
        clear_derisk(limits, st, approved_by_human=True)
    ok = LowState({s: FULL for s in EQ}, derisk=True)
    assert clear_derisk(limits, ok, approved_by_human=True).derisk is False


def test_quarter_end_band_check(limits):
    c = closes_with({s: 0.03 for s in EQ})
    px = {s: float(c[s].iloc[-1]) for s in c}
    st = LowState({s: FULL for s in EQ})
    base = contribution_plan(limits, st, {}, px, 21000.0)
    holdings = {o.symbol: Holding(o.shares, o.price, o.price) for o in base.orders}
    holdings["GLDM"] = Holding(holdings["GLDM"].quantity * 2, px["GLDM"], px["GLDM"])   # ~20% vs 10% target
    d = run_daily(limits, ASOF, st, c, holdings, base.cash_after, 0.0, month_end=False, quarter_end=True)
    sells = [o.symbol for p in d.plans for o in p.orders if o.side == "sell"]
    assert sells == ["GLDM"]


# ------------------------------------------------------------ LOW tickets pass the risk engine
def test_generated_low_tickets_pass_risk_engine(limits):
    st = LowState({"VTI": REDUCED, "RSP": FULL, "VXUS": FULL})
    p = contribution_plan(limits, st, {}, PRICES, 21000.0)
    now = datetime(2026, 12, 15, 10, 30, tzinfo=ET)
    tickets = plan_to_tickets(limits, p, {}, now)
    engine = RiskEngine(limits)
    state = PortfolioState(tiers={TierName.LOW: tier_state(TierName.LOW, 21000),
                                  TierName.MEDIUM: tier_state(TierName.MEDIUM, 10500),
                                  TierName.HIGH: tier_state(TierName.HIGH, 3500)},
                           regime="benign", rollout_phase=2)
    from trader.models import Position
    cash, positions = 21000.0, []
    for t in tickets:                       # execute in ticket order, as the broker would
        q = Quote(symbol=t.symbol, bid=t.entry - 0.01, ask=t.entry + 0.01, last=t.entry, timestamp=now)
        state.tiers[TierName.LOW] = state.tiers[TierName.LOW].model_copy(
            update={"cash": cash, "positions": list(positions)})
        d = engine.check(t, state, q, now)
        assert d.approved, (t.symbol, d.violations)
        cash -= t.cost()
        positions.append(Position(symbol=t.symbol, instrument="etf", quantity=t.quantity,
                                  avg_price=t.entry, market_price=t.entry, themes=t.themes))
    assert cash + sum(p.value for p in positions if p.symbol == "SGOV") >= 0.05 * 21000


def test_mechanical_exemption_is_low_only(limits):
    import copy
    import yaml
    from pydantic import ValidationError
    from trader.config import DEFAULT_PATH, Limits
    raw = yaml.safe_load(DEFAULT_PATH.read_text())
    bad = copy.deepcopy(raw)
    bad["process"]["mechanical_setups"].append("M1_trend_pullback")
    with pytest.raises(ValidationError):
        Limits.model_validate(bad)
    bad = copy.deepcopy(raw)
    bad["process"]["mechanical_exempt_fields"].append("thesis")
    with pytest.raises(ValidationError):
        Limits.model_validate(bad)


# ------------------------------------------------------------ tier allocation
def tiers(low, med, high, **status):
    return {TierName.LOW: tier_state(TierName.LOW, low, status=status.get("LOW", TierStatus.ACTIVE)),
            TierName.MEDIUM: tier_state(TierName.MEDIUM, med, status=status.get("MEDIUM", TierStatus.ACTIVE)),
            TierName.HIGH: tier_state(TierName.HIGH, high, status=status.get("HIGH", TierStatus.ACTIVE))}


def test_on_target_splits_60_30_10(limits):
    s = allocate_contribution(limits, tiers(21000, 10500, 3500), 1000)
    assert s.amounts == {TierName.LOW: 600, TierName.MEDIUM: 300, TierName.HIGH: 100}


def test_most_underweight_gets_cash_first(limits):
    s = allocate_contribution(limits, tiers(20000, 11000, 4000), 1000)   # LOW 57.1% vs 60%
    assert s.amounts[TierName.LOW] == 1000 and "most underweight" in s.reason


def test_underweight_fill_then_split(limits):
    # HIGH needs only ~$73 to reach 10% of the new total; the rest is split by weight.
    s = allocate_contribution(limits, tiers(21300, 10650, 3527), 1000)
    assert sum(s.amounts.values()) == pytest.approx(1000)
    assert s.amounts[TierName.HIGH] > 100


def test_halted_tier_gets_no_contribution(limits):
    s = allocate_contribution(limits, tiers(21000, 10500, 2000, HIGH=TierStatus.KILLED), 1000)
    assert s.amounts[TierName.HIGH] == 0 and "skipped" in s.reason
    assert sum(s.amounts.values()) == pytest.approx(1000)


def test_full_rebalance_threshold_and_trim_only_into_healthy(limits):
    assert not full_rebalance(limits, tiers(23000, 9000, 3000)).needed       # LOW 65.7%: under 7pp
    p = full_rebalance(limits, tiers(26000, 7000, 2000))                     # LOW 74.3%: +14pp
    assert p.needed and p.transfers[0][0] == TierName.LOW
    assert sum(a for _, _, a in p.transfers) == pytest.approx(0.143 * 35000, rel=0.01)
    blocked = full_rebalance(limits, tiers(26000, 7000, 2000, MEDIUM=TierStatus.HALTED))
    assert all(dst != TierName.MEDIUM for _, dst, _ in blocked.transfers)
    assert any("not refilled" in n for n in blocked.notes)
    assert any("tax" in n for n in p.notes)
