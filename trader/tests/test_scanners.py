from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from conftest import ET, NOW, red_team, tier_state
from trader import indicators as ind
from trader.config import TierName
from trader.models import PortfolioState, Position, Quote
from trader.risk.engine import RiskEngine
from trader.scanners.common import SymbolInfo, load_universe
from trader.scanners.high import (OptionQuote, ThemeFlag, scan_h1, scan_h2, scan_h3, scan_high,
                                  select_option)
from trader.scanners.medium import (commodity_signals, earnings_hold_ok, find_base, inventory_z,
                                    passes_universe, scan_m1, scan_m2, scan_m3, scan_m4, scan_medium)

ASOF = date(2026, 12, 11)


@pytest.fixture
def uni():
    return load_universe()


def state(regime="benign", **tiers):
    t = {TierName.LOW: tier_state(TierName.LOW, 21000), TierName.MEDIUM: tier_state(TierName.MEDIUM, 10500),
         TierName.HIGH: tier_state(TierName.HIGH, 3500)}
    t.update({TierName(k): v for k, v in tiers.items()})
    return PortfolioState(tiers=t, regime=regime, rollout_phase=2)


def frame(closes, vol=1e6, spread=0.01):
    c = pd.Series(np.asarray(closes, float), index=pd.bdate_range(end=ASOF, periods=len(closes)))
    return pd.DataFrame({"open": c, "high": c * (1 + spread), "low": c * (1 - spread), "close": c,
                         "volume": vol, "close_adj": c})


def pullback_frame():
    up = [100 + 0.4 * i for i in range(257)]
    df = frame(up + [up[-1] - 1.5, up[-1] - 3.0, up[-1] - 2.5])
    e20 = ind.ema(df["close"], 20)
    df.iloc[-2, df.columns.get_loc("low")] = float(e20.iloc[-2]) * 0.999     # touched the EMA
    return df


STOCK = SymbolInfo("ABC", "stock", "Industrials", 5e9, ("industrials",), date(2027, 2, 20))


def complete(ticket):
    return ticket.model_copy(update=dict(
        thesis="t", probability=0.6, timeframe=date(2027, 6, 30), counterargument="c",
        red_team=red_team()))


def approve(limits, cand, st, now=NOW):
    t = complete(cand.to_draft_ticket("C1", now, reference_price=cand.option.underlying_price
                                      if cand.option else cand.entry))
    px = t.reference_price
    q = Quote(symbol=t.symbol, bid=px - 0.01, ask=px + 0.01, last=px, timestamp=now)
    return RiskEngine(limits).check(t, st, q, now)


# ------------------------------------------------------------ M1
def test_m1_finds_pullback_and_sizes_within_limits(limits, uni):
    c = scan_m1(limits, uni, state(), STOCK, pullback_frame(), rs_percentile=85)
    assert c is not None and c.setup == "M1_trend_pullback"
    assert c.entry > c.stop and c.target == pytest.approx(c.entry + 2 * (c.entry - c.stop), abs=0.02)
    assert (c.entry - c.stop) * c.quantity <= 105 + 0.01
    assert c.entry * c.quantity <= 1050 + 0.01
    assert "floor(" in c.size_math and c.time_limit_days == 60


def test_m1_rejects_weak_rs_and_broken_trend(limits, uni):
    assert scan_m1(limits, uni, state(), STOCK, pullback_frame(), rs_percentile=50) is None
    down = frame([200 - 0.3 * i for i in range(260)])
    assert scan_m1(limits, uni, state(), STOCK, down, rs_percentile=90) is None


def test_m1_no_pullback_no_candidate(limits, uni):
    straight = frame([100 + 0.4 * i for i in range(260)])
    assert scan_m1(limits, uni, state(), STOCK, straight, rs_percentile=90) is None


def test_m1_caution_regime_halves_size(limits, uni):
    df = pullback_frame()
    a = scan_m1(limits, uni, state("benign"), STOCK, df, 85)
    b = scan_m1(limits, uni, state("caution"), STOCK, df, 85)
    assert (b.entry - b.stop) * b.quantity <= 52.5 + 0.01 and b.quantity <= a.quantity


def test_m1_candidate_passes_risk_engine_once_completed(limits, uni):
    st = state()
    c = scan_m1(limits, uni, st, STOCK, pullback_frame(), 85)
    d = approve(limits, c, st)
    assert d.approved, d.violations
    draft = c.to_draft_ticket("C1", NOW, c.entry)
    q = Quote(symbol="ABC", bid=c.entry - 0.01, ask=c.entry + 0.01, last=c.entry, timestamp=NOW)
    assert "INCOMPLETE_TICKET" in RiskEngine(limits).check(draft, st, q, NOW).codes


# ------------------------------------------------------------ M2
def base_frame(breakout_close=107.0, breakout_vol=3e6):
    rng = np.random.default_rng(1)
    pre = [60 + 0.2 * i for i in range(150)]
    base = list(100 + rng.uniform(-4, 4, 60))
    df = frame(pre + base + [breakout_close])
    df.iloc[-1, df.columns.get_loc("volume")] = breakout_vol
    return df


def test_find_base():
    n, hi, lo = find_base(base_frame(), 35, 0.25)
    assert n >= 55 and (hi - lo) / hi <= 0.25


def test_m2_breakout_on_volume(limits, uni):
    c = scan_m2(limits, uni, state(), STOCK, base_frame())
    assert c is not None and c.signals["volume_vs_avg"] >= 1.5
    a = c.signals["atr20"]
    assert c.entry - c.stop >= 1.5 * a - 1e-6
    assert approve(limits, c, state()).approved


def test_m2_needs_volume_and_close_above_base(limits, uni):
    assert scan_m2(limits, uni, state(), STOCK, base_frame(breakout_vol=1e6)) is None
    assert scan_m2(limits, uni, state(), STOCK, base_frame(breakout_close=101)) is None


# ------------------------------------------------------------ M3
def weekly(values, end=ASOF):
    return pd.Series(values, index=pd.date_range(end=end, periods=len(values), freq="W-FRI"))


def cot_frame(n=200, rising=True):
    idx = pd.date_range(end=ASOF, periods=n, freq="W-TUE")
    short = [300 - i if rising else 100 + i for i in range(n)]
    return pd.DataFrame({"prod_long": 200.0, "prod_short": short, "open_interest": 1000.0}, index=idx)


def seasonal_inventory(last_z=-2.0, years=6):
    n = 52 * years
    base = 400 + 20 * np.sin(np.arange(n) * 2 * np.pi / 52)
    rng = np.random.default_rng(0)
    vals = base + rng.normal(0, 5, n)
    vals[-1] = base[-1] + last_z * 12      # well outside the seasonal spread
    return weekly(vals)


def test_inventory_z():
    assert inventory_z(seasonal_inventory(-2.5), ASOF) < -1.5
    assert abs(inventory_z(seasonal_inventory(0.0), ASOF)) < 1.0


def test_commodity_signals_and_m3(limits, uni):
    sig = commodity_signals(uni, "crude", cot_frame(), {"WCESTUS1": seasonal_inventory(-2.5)}, ASOF)
    assert sig["cot"] is True and sig["inventory"] is True and sig["count"] == 2
    assert sig["curve"] is None and sig["weather"] is None          # no data: not counted
    uso = SymbolInfo("USO", "etf", "Energy", None, ("energy",))
    c = scan_m3(limits, uni, state(), "crude", uso, frame([60 + 0.1 * i for i in range(120)]), sig)
    assert c is not None and "energy" in c.themes and c.time_limit_days == 90


def test_m3_needs_two_signals_and_uptrend(limits, uni):
    one = commodity_signals(uni, "crude", cot_frame(rising=False), {"WCESTUS1": seasonal_inventory(-2.5)}, ASOF)
    assert one["count"] == 1
    uso = SymbolInfo("USO", "etf", "Energy", None, ("energy",))
    up = frame([60 + 0.1 * i for i in range(120)])
    assert scan_m3(limits, uni, state(), "crude", uso, up, one) is None
    two = commodity_signals(uni, "crude", cot_frame(), {"WCESTUS1": seasonal_inventory(-2.5)}, ASOF)
    falling = frame([80 - 0.1 * i for i in range(120)])
    assert scan_m3(limits, uni, state(), "crude", uso, falling, two) is None


# ------------------------------------------------------------ M4
def test_m4_only_in_hostile_regime_with_index_downtrend(limits, uni):
    sh = SymbolInfo("SH", "inverse_etf", None, None, ("hedge_index",))
    sh_df = frame([30 + 0.02 * i for i in range(60)])
    spy_down = frame([600 - 0.5 * i for i in range(260)])
    assert scan_m4(limits, uni, state("benign"), sh, sh_df, spy_down) is None
    c = scan_m4(limits, uni, state("hostile"), sh, sh_df, spy_down)
    assert c is not None and c.instrument == "inverse_etf" and c.time_limit_days == 30
    assert approve(limits, c, state("hostile")).approved
    spy_up = frame([400 + 0.5 * i for i in range(260)])
    assert scan_m4(limits, uni, state("hostile"), sh, sh_df, spy_up) is None


def test_m4_without_theme_metadata_still_passes_risk(limits, uni):
    """A hedge ETF with no theme tags gets 'hedge_index', so the ticket isn't INCOMPLETE."""
    sh = SymbolInfo("SH", "inverse_etf")
    c = scan_m4(limits, uni, state("hostile"), sh, frame([30 + 0.02 * i for i in range(60)]),
                frame([600 - 0.5 * i for i in range(260)]))
    assert c.themes == ["hedge_index"]
    assert approve(limits, c, state("hostile")).approved


# ------------------------------------------------------------ universe and earnings
def test_universe_filters(limits):
    df = frame([50.0] * 30)
    assert passes_universe(limits, STOCK, df)[0]
    assert not passes_universe(limits, STOCK, frame([8.0] * 30))[0]
    assert not passes_universe(limits, STOCK, frame([50.0] * 30, vol=1000))[0]
    assert not passes_universe(limits, SymbolInfo("X", "stock", "S", None), df)[0]
    assert passes_universe(limits, SymbolInfo("XLE", "etf"), df)[0]   # ETFs: no market-cap test


def test_earnings_hold_rule(limits):
    assert earnings_hold_ok(limits, 1000, 0.12, 10500)        # $120 <= $157.50
    assert not earnings_hold_ok(limits, 1000, 0.20, 10500)    # $200 > $157.50


def test_scan_medium_skips_held_and_logs(limits, uni):
    held = tier_state(TierName.MEDIUM, 10500, positions=[Position(
        symbol="ABC", instrument="stock", quantity=1, avg_price=100, market_price=100, stop=95)])
    infos = {"ABC": STOCK, "LOW1": SymbolInfo("LOW1", "stock", "S", 5e9)}
    cands, log = scan_medium(limits, uni, state(MEDIUM=held), ASOF,
                             {"ABC": pullback_frame(), "LOW1": frame([5.0] * 60)}, infos)
    assert not any(c.symbol == "ABC" for c in cands)
    assert any("LOW1" in line and "price" in line for line in log)


# ------------------------------------------------------------ H1
GOOD = ThemeFlag("quantum", frozenset({"patents", "github", "grants"}), True)
QSTOCK = SymbolInfo("QQQX", "stock", "Technology", 3e9, ("quantum",), date(2027, 3, 5))


def test_h1_needs_three_signal_families_and_price_check(limits, uni):
    up = frame([20 + 0.05 * i for i in range(120)])
    c, _ = scan_h1(limits, uni, state(), QSTOCK, up, {"quantum": GOOD})
    assert c is not None and (c.entry - c.stop) * c.quantity <= 70 + 0.01
    two = ThemeFlag("quantum", frozenset({"patents", "github"}), True)
    assert scan_h1(limits, uni, state(), QSTOCK, up, {"quantum": two})[0] is None
    priced = ThemeFlag("quantum", GOOD.signal_families, False)
    c, why = scan_h1(limits, uni, state(), QSTOCK, up, {"quantum": priced})
    assert c is None and "price check" in why


def test_h1_blocked_in_hostile_and_without_confirmation(limits, uni):
    up = frame([20 + 0.05 * i for i in range(120)])
    assert scan_h1(limits, uni, state("hostile"), QSTOCK, up, {"quantum": GOOD})[0] is None
    down = frame([30 - 0.05 * i for i in range(120)])
    assert scan_h1(limits, uni, state(), QSTOCK, down, {"quantum": GOOD})[1] == "no price confirmation"


def test_h1_candidate_passes_risk_engine(limits, uni):
    up = frame([20 + 0.05 * i for i in range(120)])
    c, _ = scan_h1(limits, uni, state(), QSTOCK, up, {"quantum": GOOD})
    assert approve(limits, c, state()).approved


def test_scan_high_logs_reasons(limits, uni):
    cands, log = scan_high(limits, uni, state(), ASOF, {"QQQX": frame([20 + 0.05 * i for i in range(120)]),
                                                         "OTHER": frame([20.0] * 120)},
                           {"QQQX": QSTOCK, "OTHER": SymbolInfo("OTHER", "stock", "T", 3e9, ("nothing",), date(2027, 3, 5))},
                           {"quantum": GOOD})
    assert [c.symbol for c in cands] == ["QQQX"] and any("OTHER" in l for l in log)


# ------------------------------------------------------------ options
def chain(asof=ASOF, call_ask=0.60, leg_spread=0.05):
    out = []
    for days in (30, 95, 125, 200):
        exp = asof + timedelta(days=days)
        for k, d in ((18, 0.70), (20, 0.50), (21, 0.42), (22, 0.35), (24, 0.20)):
            ask = call_ask * (d / 0.42) if k != 21 else call_ask
            out.append(OptionQuote(exp, k, "C", round(ask * (1 - leg_spread), 3), round(ask, 3), d, 1500))
    return out


def test_long_call_when_within_budget(limits, uni):
    spec, why = select_option(limits, uni, state(), chain(), ASOF, 20.5, bullish=True)
    assert spec.structure == "long_call" and 60 <= spec.dte <= 180
    assert spec.max_loss_per_contract * spec.contracts <= 70 + 0.01
    assert 0.30 <= abs(spec.net_delta) <= 0.60


def test_debit_spread_when_single_option_too_expensive(limits, uni):
    # tight legs (0.5%), so the spread's combined bid/ask stays within 10% of its mid
    spec, why = select_option(limits, uni, state(), chain(call_ask=1.50, leg_spread=0.005), ASOF, 20.5, bullish=True)
    assert spec is not None and spec.structure == "call_debit_spread"
    assert spec.max_loss_per_contract * spec.contracts <= 70 + 0.01 and "debit spread" in why


def test_illiquid_or_out_of_window_rejected(limits, uni):
    thin = [OptionQuote(q.expiry, q.strike, q.right, q.bid, q.ask, q.delta, 100) for q in chain()]
    assert select_option(limits, uni, state(), thin, ASOF, 20.5, True)[0] is None
    short = [q for q in chain() if (q.expiry - ASOF).days == 30]
    assert select_option(limits, uni, state(), short, ASOF, 20.5, True)[0] is None


def test_h2_candidate_passes_risk_engine(limits, uni):
    c, why = scan_h2(limits, uni, state(), QSTOCK, chain(), ASOF, 20.5, True, {"quantum": GOOD})
    assert c is not None, why
    d = approve(limits, c, state())
    assert d.approved, d.violations


def test_h3_expiry_after_catalyst(limits, uni):
    cat = ASOF + timedelta(days=110)
    c, _ = scan_h3(limits, uni, state(), QSTOCK, chain(), ASOF, 20.5, True, "FDA PDUFA", cat)
    assert c.option.expiry >= cat + timedelta(days=7) and c.thesis_event == "FDA PDUFA"
    assert "cancelled or delayed" in c.invalidation


def test_hostile_blocks_bullish_options_not_puts(limits, uni):
    assert scan_h2(limits, uni, state("hostile"), QSTOCK, chain(), ASOF, 20.5, True, {"quantum": GOOD})[0] is None
    # hostile regime: budget is 0.25 x $70 = $17.50, so only cheap options fit
    puts = [OptionQuote(q.expiry, q.strike, "P", q.bid, q.ask, -q.delta, q.open_interest) for q in chain(call_ask=0.15)]
    c, why = scan_h2(limits, uni, state("hostile"), QSTOCK, puts, ASOF, 20.5, False, {"quantum": GOOD})
    assert c is not None and c.option.structure in ("long_put", "put_debit_spread"), why


def test_wide_combo_spread_rejected_even_if_legs_liquid(limits, uni):
    """Legs at 5% bid/ask each: the vertical's natural spread is far over 10% of its mid."""
    spec, why = select_option(limits, uni, state(), chain(call_ask=1.50, leg_spread=0.05), ASOF, 20.5, True)
    assert spec is None


def test_stock_without_earnings_date_skipped(limits, uni):
    nodate = SymbolInfo("QQQX", "stock", "Technology", 3e9, ("quantum",))
    c, why = scan_h1(limits, uni, state(), nodate, frame([20 + 0.05 * i for i in range(120)]), {"quantum": GOOD})
    assert c is None and "earnings" in why
    cands, log = scan_medium(limits, uni, state(), ASOF, {"ABC": pullback_frame()},
                             {"ABC": SymbolInfo("ABC", "stock", "Industrials", 5e9)})
    assert not cands and any("earnings date unknown" in l for l in log)
