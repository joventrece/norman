"""Every test here tries to break a risk rule and asserts the engine says no.

Each rule also has a 'control' showing the same ticket passes when the
violation is removed, so a test can't pass just because the engine rejects
everything.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from conftest import NOW, ET, make_option_ticket, make_ticket, position, quote, tier_state
from trader.config import TierName
from trader.models import ClosedTrade, ScheduledEvent, TierStatus


def run(engine, ticket, state, q=None, now=NOW, stage="proposal"):
    q = q if q is not None else quote(ticket.symbol, ticket.reference_price)
    return engine.check(ticket, state, q, now, stage)


def assert_violates(decision, code):
    assert not decision.approved, "ticket was approved but should have been rejected"
    assert code in decision.codes, f"expected {code}, got {decision.codes}"


# ------------------------------------------------------------ controls
def test_valid_medium_ticket_passes(engine, state):
    d = run(engine, make_ticket(), state)
    assert d.approved, d.violations
    d = run(engine, make_ticket(), state, stage="execution")
    assert d.approved, d.violations


def test_valid_high_option_ticket_passes(engine, state):
    d = run(engine, make_option_ticket(), state)
    assert d.approved, d.violations


def test_valid_low_etf_ticket_passes(engine, state):
    t = make_ticket(tier=TierName.LOW, setup="L_strategic", symbol="VTI", instrument="etf",
                    quantity=10, entry=300, stop=None, sector=None, themes=["us_equity"],
                    earnings_date=None, reference_price=300)
    d = run(engine, t, state)
    assert d.approved, d.violations


# ------------------------------------------------------------ ticket completeness
@pytest.mark.parametrize("field,value", [
    ("thesis", ""), ("counterargument", "  "), ("invalidation", ""), ("entry_trigger", ""),
    ("size_math", ""), ("probability", None), ("probability", 0.0), ("probability", 1.0),
    ("timeframe", None), ("timeframe", date(2026, 1, 1)), ("target", None),
    ("time_limit_days", None), ("themes", []), ("stop", None),
])
def test_incomplete_ticket_rejected(engine, state, field, value):
    d = run(engine, make_ticket(**{field: value}), state)
    assert_violates(d, "INCOMPLETE_TICKET" if field != "stop" else "BAD_STOP")


def test_missing_red_team(engine, state):
    assert_violates(run(engine, make_ticket(red_team=None), state), "NO_RED_TEAM")


def test_unknown_setup(engine, state):
    assert_violates(run(engine, make_ticket(setup="YOLO"), state), "UNKNOWN_SETUP")


def test_stock_needs_sector_and_earnings_date(engine, state):
    assert_violates(run(engine, make_ticket(sector=None), state), "INCOMPLETE_TICKET")
    assert_violates(run(engine, make_ticket(earnings_date=None), state), "INCOMPLETE_TICKET")


# ------------------------------------------------------------ halts and kill switches
def test_global_kill_switch(engine, state):
    s = state.model_copy(update={"global_kill": True})
    assert_violates(run(engine, make_ticket(), s), "GLOBAL_KILL")


@pytest.mark.parametrize("status", [TierStatus.HALTED, TierStatus.KILLED, TierStatus.REVIEW])
def test_halted_tier(engine, state, status):
    state.tiers[TierName.MEDIUM] = state.tiers[TierName.MEDIUM].model_copy(update={"status": status})
    assert_violates(run(engine, make_ticket(), state), "TIER_HALTED")


def test_low_drawdown_blocks_equity_buys_not_bonds(engine, state):
    state.tiers[TierName.LOW] = tier_state(TierName.LOW, 19000, unit_value=0.89)
    eq = make_ticket(tier=TierName.LOW, setup="L_strategic", symbol="VTI", instrument="etf",
                     quantity=5, entry=300, stop=None, sector=None, themes=["us_equity"],
                     earnings_date=None, reference_price=300)
    assert_violates(run(engine, eq, state), "LOW_DERISK")
    bond = eq.model_copy(update={"symbol": "IEF", "entry": 95, "reference_price": 95, "themes": ["rates"]})
    assert run(engine, bond, state).approved


def test_medium_drawdown_halt_at_20pct(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 8400, unit_value=0.80)
    assert_violates(run(engine, make_ticket(quantity=5), state), "DRAWDOWN_HALT")


def test_medium_drawdown_10pct_halves_risk(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 9400, unit_value=0.89)
    # $50 loss > 0.5% x 9400 = $47
    assert_violates(run(engine, make_ticket(), state), "RISK_PER_TRADE")
    assert run(engine, make_ticket(quantity=9), state).approved   # $45


def test_high_drawdown_kill_at_35pct(engine, state):
    state.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 2275, unit_value=0.65)
    assert_violates(run(engine, make_option_ticket(), state), "DRAWDOWN_KILL")


def test_high_daily_loss_limit(engine, state):
    state.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 3350, unit_value=0.957,
                                            peak_unit_value=1.0, prior_close_unit_value=1.0)
    assert_violates(run(engine, make_option_ticket(), state), "DAILY_LOSS_LIMIT")


def test_high_next_day_after_daily_loss_halves_risk(engine, state):
    state.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 3500, daily_loss_breached_prev_day=True)
    # $65 premium > 1% x 3500 = $35
    assert_violates(run(engine, make_option_ticket(), state), "RISK_PER_TRADE")


def test_high_kill_cooloff(engine, state):
    state.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 3500, killed_at=NOW - timedelta(days=10))
    assert_violates(run(engine, make_option_ticket(), state), "KILL_COOLOFF")


# ------------------------------------------------------------ rollout gates
def test_phase1_no_trading(engine, state):
    s = state.model_copy(update={"rollout_phase": 1})
    assert_violates(run(engine, make_ticket(), s), "ROLLOUT_PHASE")


def test_live_tier_blocked_in_paper_phase(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, is_live=True)
    assert_violates(run(engine, make_ticket(), state), "ROLLOUT_PHASE")


def test_high_not_live_in_phase3(engine, state, limits):
    from trader.risk.engine import RiskEngine
    live = RiskEngine(limits.model_copy(update={"mode": "live"}))
    s = state.model_copy(update={"rollout_phase": 3})
    s.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 3500, is_live=True)
    assert_violates(run(live, make_option_ticket(), s), "ROLLOUT_PHASE")


@pytest.mark.parametrize("phase,equity,months", [(4, 12000, 12), (5, 9000, 12), (5, 12000, 5)])
def test_futures_locked(engine, state, phase, equity, months):
    s = state.model_copy(update={"rollout_phase": phase})
    s.tiers[TierName.HIGH] = tier_state(TierName.HIGH, equity, live_months=months)
    t = make_ticket(tier=TierName.HIGH, setup="H1_theme_equity", symbol="MES", instrument="future",
                    quantity=1, entry=100, stop=99, sector="Index", themes=["index"],
                    earnings_date=None)
    assert_violates(run(engine, t, s), "FUTURES_LOCKED")


# ------------------------------------------------------------ instruments
def test_no_short_selling(engine, state):
    assert_violates(run(engine, make_ticket(side="sell_short"), state), "NO_SHORTING")
    assert_violates(run(engine, make_ticket(side="sell"), state), "NO_SHORTING")


@pytest.mark.parametrize("kw", [dict(instrument="leveraged_etf"), dict(leverage=2.0)])
def test_no_leverage(engine, state, kw):
    assert_violates(run(engine, make_ticket(**kw), state), "NO_LEVERAGE")


def test_inverse_etf_rules(engine, state):
    inv = make_ticket(symbol="SH", instrument="inverse_etf", setup="M4_inverse_hedge",
                      sector=None, earnings_date=None, themes=["hedge_index"])
    assert_violates(run(engine, inv, state), "INVERSE_REGIME")
    hostile = state.model_copy(update={"regime": "hostile"})
    assert run(engine, inv.model_copy(update={"quantity": 2}), hostile).approved
    assert_violates(run(engine, inv.model_copy(update={"leverage": 2.0}), hostile), "NO_LEVERAGE")
    hi = inv.model_copy(update={"tier": TierName.HIGH, "setup": "H1_theme_equity"})
    assert_violates(run(engine, hi, hostile), "INSTRUMENT_NOT_ALLOWED")


def test_low_rejects_single_stocks_and_non_sleeve_etfs(engine, state):
    t = make_ticket(tier=TierName.LOW, setup="L_strategic")
    assert_violates(run(engine, t, state), "INSTRUMENT_NOT_ALLOWED")
    t = make_ticket(tier=TierName.LOW, setup="L_strategic", symbol="ARKK", instrument="etf",
                    sector=None, earnings_date=None)
    assert_violates(run(engine, t, state), "INSTRUMENT_NOT_ALLOWED")


def test_medium_rejects_options(engine, state):
    t = make_option_ticket(tier=TierName.MEDIUM, setup="M1_trend_pullback")
    assert_violates(run(engine, t, state), "INSTRUMENT_NOT_ALLOWED")
    assert_violates(run(engine, t, state), "OPTION_NOT_ALLOWED")


@pytest.mark.parametrize("opt", [
    dict(structure="naked_put", defined_risk=False),
    dict(structure="naked_call", defined_risk=False),
    dict(structure="credit_spread"),
    dict(max_loss_per_contract=500.0),
])
def test_high_rejects_undefined_risk_options(engine, state, opt):
    assert_violates(run(engine, make_option_ticket(option=opt), state), "OPTION_NOT_ALLOWED")


@pytest.mark.parametrize("opt,code", [
    (dict(dte=30), "OPTION_DTE"), (dict(dte=365), "OPTION_DTE"),
    (dict(open_interest=100), "OPTION_LIQUIDITY"),
    (dict(bid=0.50, ask=0.80), "OPTION_LIQUIDITY"),
    (dict(structure="long_call", net_delta=0.15), "OPTION_DELTA"),
    (dict(structure="long_call", net_delta=0.80), "OPTION_DELTA"),
])
def test_high_option_quality_rules(engine, state, opt, code):
    assert_violates(run(engine, make_option_ticket(option=opt), state), code)


def test_high_option_premium_over_2pct(engine, state):
    t = make_option_ticket(option=dict(debit_per_contract=80.0, max_loss_per_contract=80.0))
    assert_violates(run(engine, t, state), "RISK_PER_TRADE")


def test_hostile_regime_blocks_high_longs_not_puts(engine, state):
    s = state.model_copy(update={"regime": "hostile"})
    assert_violates(run(engine, make_option_ticket(option=dict(debit_per_contract=15.0, max_loss_per_contract=15.0)), s),
                    "HOSTILE_REGIME")
    put = make_option_ticket(option=dict(structure="put_debit_spread", net_delta=-0.25,
                                         debit_per_contract=15.0, max_loss_per_contract=15.0))
    assert "HOSTILE_REGIME" not in run(engine, put, s).codes


# ------------------------------------------------------------ sizing
def test_risk_per_trade_medium(engine, state):
    # 22 shares x $5 = $110 > $105
    assert_violates(run(engine, make_ticket(quantity=22, entry=50, stop=45, reference_price=50), state),
                    "RISK_PER_TRADE")


def test_caution_regime_halves_risk(engine, state):
    s = state.model_copy(update={"regime": "caution"})
    assert_violates(run(engine, make_ticket(quantity=20, entry=50, stop=47, reference_price=50), s),
                    "RISK_PER_TRADE")  # $60 > $52.50


def test_stop_must_be_below_entry(engine, state):
    assert_violates(run(engine, make_ticket(stop=101), state), "BAD_STOP")


def test_max_open_risk(engine, state):
    # 6% of 10,500 = 630. Existing risk 7 x $85 = 595, plus $50 new = 645.
    pos = [position(symbol=f"P{i}", sector=f"S{i}", themes=[f"t{i}"], quantity=17, stop=95)
           for i in range(7)]
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=pos)
    assert_violates(run(engine, make_ticket(), state), "MAX_OPEN_RISK")


def test_max_position_pct(engine, state):
    assert_violates(run(engine, make_ticket(quantity=11, stop=99), state), "MAX_POSITION")
    state.tiers[TierName.MEDIUM] = tier_state(
        TierName.MEDIUM, 10500, positions=[position(symbol="ABC", quantity=5, market_price=110, avg_price=100,
                                                    sector="Industrials", themes=["industrials"])])
    assert_violates(run(engine, make_ticket(action="add", quantity=6, stop=99), state), "MAX_POSITION")


def test_max_positions(engine, state):
    pos = [position(symbol=f"P{i}", sector=f"S{i}", themes=[f"t{i}"], quantity=1, stop=99) for i in range(8)]
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=pos)
    assert_violates(run(engine, make_ticket(), state), "MAX_POSITIONS")


def test_sector_cap(engine, state):
    pos = [position(symbol=f"P{i}", sector="Industrials", themes=[f"t{i}"], quantity=10, stop=99)
           for i in range(3)]
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=pos)
    assert_violates(run(engine, make_ticket(), state), "SECTOR_CAP")


def test_no_margin(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, cash=500)
    assert_violates(run(engine, make_ticket(), state), "INSUFFICIENT_CASH")


def test_low_min_cash(engine, state):
    state.tiers[TierName.LOW] = tier_state(TierName.LOW, 21000, cash=1200)
    t = make_ticket(tier=TierName.LOW, setup="L_strategic", symbol="VTI", instrument="etf",
                    quantity=1, entry=300, stop=None, sector=None, themes=["us_equity"],
                    earnings_date=None, reference_price=300)
    assert_violates(run(engine, t, state), "MIN_CASH")


# ------------------------------------------------------------ portfolio-wide
def test_theme_cap_across_all_tiers_with_lookthrough(engine, state):
    # Total = 35,000; cap = 8,750. LOW VTI 9,000 x 32% AI look-through = 2,880;
    # MEDIUM chips 900 x 3 = 2,700; HIGH AI 2,000 -> 7,580. New $1,200 AI ticket -> 8,780.
    state.tiers[TierName.LOW] = tier_state(TierName.LOW, 21000, positions=[
        position(symbol="VTI", instrument="etf", quantity=30, market_price=300, avg_price=300,
                 stop=None, themes=["us_equity"], lookthrough={"megacap_index": 0.32})])
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=[
        position(symbol=f"C{i}", quantity=9, sector=f"S{i}", themes=["semiconductors"], stop=99)
        for i in range(3)])
    state.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 3500, positions=[
        position(symbol="H1", quantity=20, themes=["ai"], stop=99.5, sector="Tech")])
    t = make_ticket(quantity=12, stop=99.5, themes=["power_utilities"], sector="Utilities")
    assert_violates(run(engine, t, state), "THEME_CAP")
    assert "THEME_CAP" not in run(engine, t.model_copy(update={"quantity": 11}), state).codes


def test_theme_lookthrough_modes(limits, state):
    from trader.risk.engine import RiskEngine
    state.tiers[TierName.LOW] = tier_state(TierName.LOW, 21000, positions=[
        position(symbol="VTI", instrument="etf", quantity=10, market_price=100, avg_price=100,
                 stop=None, themes=["us_equity"], lookthrough={"megacap_index": 0.3})])
    exp = lambda mode: RiskEngine(limits.model_copy(update={"portfolio": limits.portfolio.model_copy(
        update={"theme_lookthrough": mode})})).theme_exposure(state).get("ai", 0.0)
    assert exp("full") == pytest.approx(300)
    assert exp("half") == pytest.approx(150)
    assert exp("exclude_low") == pytest.approx(0)


def test_theme_open_risk_cap(engine, state):
    # 3% of 35,000 = 1,050 open risk on one theme.
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=[
        position(symbol="E1", quantity=10, stop=50, themes=["energy"], sector="S1")])  # $500
    state.tiers[TierName.HIGH] = tier_state(TierName.HIGH, 3500, positions=[
        position(symbol="E2", quantity=10, stop=48, themes=["energy"], sector="S2")])  # $520
    t = make_ticket(themes=["energy"], sector="Energy")
    assert_violates(run(engine, t, state), "THEME_RISK_CAP")


def test_no_averaging_down(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=[
        position(symbol="ABC", quantity=5, avg_price=100, market_price=97, stop=95,
                 sector="Industrials", themes=["industrials"])])
    t = make_ticket(action="add", quantity=5, entry=97, stop=94, reference_price=97)
    assert_violates(run(engine, t, state, quote("ABC", 97)), "AVERAGING_DOWN")


def test_no_size_up_after_loss(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500,
                                              last_closed_trade=ClosedTrade(risk_pct=0.004, pnl=-42))
    assert_violates(run(engine, make_ticket(), state), "SIZE_UP_AFTER_LOSS")   # 0.48% > 0.40%
    assert run(engine, make_ticket(quantity=8), state).approved               # 0.38%


def test_no_widening_stops(engine, state):
    state.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, positions=[
        position(symbol="ABC", stop=95, sector="Industrials")])
    widen = make_ticket(action="modify_stop", new_stop=92)
    assert_violates(run(engine, widen, state), "WIDENED_STOP")
    assert run(engine, make_ticket(action="modify_stop", new_stop=97), state).approved


def test_global_event_blackout(engine, state):
    s = state.model_copy(update={"events": [ScheduledEvent(name="CPI", at=NOW + timedelta(hours=20))]})
    assert_violates(run(engine, make_ticket(), s), "EVENT_BLACKOUT")
    assert run(engine, make_ticket(thesis_event="CPI"), s).approved
    far = state.model_copy(update={"events": [ScheduledEvent(name="CPI", at=NOW + timedelta(hours=30))]})
    assert run(engine, make_ticket(), far).approved


def test_tagged_event_blackout_only_hits_tagged_tickets(engine, state):
    s = state.model_copy(update={"events": [ScheduledEvent(name="EIA_PETROLEUM_WEEKLY",
                                                           at=NOW + timedelta(hours=12))]})
    assert_violates(run(engine, make_ticket(themes=["energy"], sector="Energy"), s), "EVENT_BLACKOUT")
    assert run(engine, make_ticket(), s).approved


def test_earnings_blackout(engine, state):
    t = make_ticket(earnings_date=date(2026, 12, 18))
    assert_violates(run(engine, t, state), "EARNINGS_BLACKOUT")
    assert run(engine, t.model_copy(update={"thesis_event": "EARNINGS"}), state).approved


def test_stress_test_blocks_at_threshold(engine, state):
    s = state.model_copy(update={"stress_projected_loss": 0.26})
    assert_violates(run(engine, make_ticket(), s), "STRESS_BLOCK")
    s = state.model_copy(update={"stress_projected_loss": 0.22})   # alert only
    assert run(engine, make_ticket(), s).approved


# ------------------------------------------------------------ tail hedge
def tail_hedge(**opt):
    o = dict(structure="put_debit_spread", net_delta=-0.2, debit_per_contract=120.0,
             max_loss_per_contract=120.0, underlying_price=600.0, dte=100)
    o.update(opt)
    return make_option_ticket(tier=TierName.MEDIUM, setup="TAIL_HEDGE", symbol="XSP",
                              themes=["hedge"], sector=None, option=o, reference_price=600)


def test_tail_hedge_allowed_in_budget(engine, state):
    d = run(engine, tail_hedge(), state)
    assert d.approved, d.violations


def test_tail_hedge_over_budget(engine, state):
    # quarterly budget = 35,000 x 1.5% / 4 = 131.25
    assert_violates(run(engine, tail_hedge(debit_per_contract=140.0, max_loss_per_contract=140.0), state),
                    "TAIL_HEDGE_BUDGET")


def test_tail_hedge_must_be_xsp_put_spread(engine, state):
    assert_violates(run(engine, tail_hedge(structure="call_debit_spread", net_delta=0.2), state),
                    "OPTION_NOT_ALLOWED")


def test_tail_hedge_wrong_tier(engine, state):
    t = tail_hedge().model_copy(update={"tier": TierName.HIGH})
    assert_violates(run(engine, t, state), "UNKNOWN_SETUP")


# ------------------------------------------------------------ data and execution
def test_stale_or_missing_data(engine, state):
    t = make_ticket()
    assert_violates(engine.check(t, state, None, NOW), "STALE_DATA")
    assert_violates(run(engine, t, state, quote(ts=NOW - timedelta(minutes=16))), "STALE_DATA")
    assert_violates(run(engine, t, state, quote(symbol="XYZ")), "STALE_DATA")


def test_market_orders_rejected(engine, state):
    assert_violates(run(engine, make_ticket(order_type="market"), state), "MARKET_ORDER")


def test_ticket_expires_after_30_minutes(engine, state):
    later = NOW + timedelta(minutes=31)
    assert_violates(run(engine, make_ticket(), state, quote(ts=later), now=later, stage="execution"),
                    "TICKET_EXPIRED")


def test_price_moved_more_than_1pct(engine, state):
    assert_violates(run(engine, make_ticket(), state, quote(mid=101.2), stage="execution"), "PRICE_MOVED")


@pytest.mark.parametrize("when", [
    datetime(2026, 12, 15, 9, 35, tzinfo=ET),     # opening minutes
    datetime(2026, 12, 15, 15, 55, tzinfo=ET),    # into the close
    datetime(2026, 12, 19, 11, 0, tzinfo=ET),     # Saturday
])
def test_order_window(engine, state, when):
    t = make_ticket(created_at=when)
    assert_violates(run(engine, t, state, quote(ts=when), now=when, stage="execution"),
                    "OUTSIDE_ORDER_WINDOW")


def test_exits_allowed_when_killed(engine, state):
    s = state.model_copy(update={"global_kill": True})
    s.tiers[TierName.MEDIUM] = tier_state(TierName.MEDIUM, 10500, status=TierStatus.KILLED,
                                          positions=[position(symbol="ABC")])
    close = make_ticket(action="close", side="sell", quantity=10)
    assert run(engine, close, s).approved
    assert_violates(run(engine, close.model_copy(update={"quantity": 11}), s), "REDUCE_EXCEEDS_POSITION")


def test_naive_datetime_rejected(engine, state):
    with pytest.raises(ValueError):
        engine.check(make_ticket(), state, quote(), NOW.replace(tzinfo=None))
