"""Backtester tests on synthetic data: fidelity (no lookahead, next-day fills,
contributions), exits, halts/kills, lot accounting, no margin, proxies, metrics."""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from trader.backtest.engine import Backtester, Holding, Lot, load_bt_config
from trader.backtest.metrics import perf, report, to_markdown, trade_stats
from trader.backtest.proxies import build, coverage, splice, tbill_index
from trader.config import TierName, load_limits
from trader.models import TierStatus
from trader.nav import TOTAL
from trader.regime import regime_frame, regime_history
from trader.scanners.common import SymbolInfo, load_universe

IDX = pd.bdate_range("2014-06-02", "2016-12-30")
START, END = date(2016, 1, 4), date(2016, 3, 31)
OTHER = {"SPY", "QQQ", "HYG", "IEF", "SH", "PSQ", "AOR"}


def bars(close, idx=IDX, gap=0.0):
    c = pd.Series(np.asarray(close, float), index=idx)
    o = c.shift(1).fillna(c) * (1 + gap)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996,
                         "close": c, "volume": 5e6, "close_adj": c})


def walk(seed, mu=0.07, sig=0.15, idx=IDX):
    r = np.random.default_rng(seed).normal(mu / 252, sig / math.sqrt(252), len(idx))
    return 100 * np.exp(np.cumsum(r))


@pytest.fixture(scope="module")
def lim():
    return load_limits()


@pytest.fixture(scope="module")
def uni():
    return load_universe()


@pytest.fixture(scope="module")
def bt():
    return load_bt_config()


def universe_prices(lim, flat=False):
    syms = sorted(set(lim.tiers.LOW.sleeves) | OTHER)
    return {s: bars(np.full(len(IDX), 100.0) if flat else walk(i)) for i, s in enumerate(syms)}


def infos(s, d):
    return SymbolInfo(s, "inverse_etf" if s in ("SH", "PSQ") else "etf")


def make(lim, uni, bt, prices=None, vix=15.0, **kw):
    prices = prices or universe_prices(lim)
    v = pd.Series(vix, index=IDX)
    return Backtester(lim, uni, bt, prices, infos, v, v * 1.1, **kw)


# ------------------------------------------------------------------ regime
def test_regime_frame_matches_compute_regime(lim):
    c = pd.Series(walk(7, sig=0.25), index=IDX)
    vix = pd.Series(np.random.default_rng(3).uniform(11, 40, len(IDX)), index=IDX)
    vix3m = vix * np.random.default_rng(4).uniform(0.9, 1.2, len(IDX))
    credit = pd.Series(walk(9, sig=0.1), index=IDX)
    frame = regime_frame(lim, c, vix, vix3m, credit)
    dates = [d.date() for d in IDX[260::7]]
    hist = regime_history(lim, dates, index_close=c, vix=vix, vix3m=vix3m, credit=credit)
    assert len(hist) == len(dates)
    for d, row in hist.iterrows():
        f = frame.loc[pd.Timestamp(d)]
        assert f["regime"] == row["regime"], d
        for comp in ("trend", "chop", "vol", "credit"):
            assert f[comp] == row[comp], (d, comp)
    assert len(set(frame["regime"].iloc[260:])) >= 2          # the fixture actually exercises the rules


def test_regime_frame_unknown_when_input_stale(lim):
    c = pd.Series(walk(1), index=IDX)
    vix = pd.Series(15.0, index=IDX[IDX < "2016-02-01"])      # VIX stops updating
    frame = regime_frame(lim, c, vix, vix * 1.1, c)
    assert frame.loc["2016-02-15", "regime"] == "unknown"
    assert frame.loc["2016-01-29", "regime"] != "unknown"


# ------------------------------------------------------------------ fidelity
def test_no_lookahead(lim, uni, bt):
    """Changing every price after day D must not change anything up to and including D."""
    p1 = universe_prices(lim)
    p2 = {s: df.copy() for s, df in p1.items()}
    cut = pd.Timestamp("2016-02-12")
    for df in p2.values():
        df.loc[df.index > cut, ["open", "high", "low", "close", "close_adj"]] *= 0.5
    r1 = make(lim, uni, bt, p1).run(START, END)
    r2 = make(lim, uni, bt, p2).run(START, END)
    n = sum(d <= cut.date() for d in r1.dates)
    for k in r1.equity:
        assert r1.equity[k][:n] == pytest.approx(r2.equity[k][:n])
    assert [f for f in r1.fills if f.date <= cut.date()] == [f for f in r2.fills if f.date <= cut.date()]
    assert r1.equity[TOTAL][n + 5] != pytest.approx(r2.equity[TOTAL][n + 5])


def test_orders_fill_next_day_at_open_with_slippage(lim, uni, bt):
    p = universe_prices(lim)
    res = make(lim, uni, bt, p).run(START, END)
    assert res.fills, "starting cash should be invested"
    first = min(f.date for f in res.fills)
    assert first > START                                       # day-1 close signal -> day-2 fill
    for f in res.fills:
        if f.tier == "LOW" and f.side == "buy":
            op = float(p[f.symbol].loc[pd.Timestamp(f.date), "open"])
            assert f.price == pytest.approx(op * (1 + bt.costs.slippage_bps["etf"] / 1e4))


def test_contributions_and_unit_value(lim, uni, bt):
    res = make(lim, uni, bt, universe_prices(lim, flat=True)).run(START, END)
    months = len({(d.year, d.month) for d in res.dates})
    assert res.contributions[TOTAL] == pytest.approx(lim.capital.starting_capital
                                                     + (months - 1) * lim.capital.monthly_contribution)
    assert sum(res.contributions[t.value] for t in TierName) == pytest.approx(res.contributions[TOTAL])
    # flat prices: deposits must not move the unit value; only trading costs do (down, slightly)
    uv = res.unit_value[TOTAL]
    assert 0.995 < uv[-1] <= 1.0
    assert res.equity[TOTAL][-1] == pytest.approx(res.contributions[TOTAL] - res.costs_paid, rel=1e-6)


def test_low_sleeve_history_required(lim, uni, bt):
    p = universe_prices(lim)
    p["DBMF"] = p["DBMF"][p["DBMF"].index > "2015-11-01"]
    with pytest.raises(ValueError, match="DBMF"):
        make(lim, uni, bt, p).run(START, END)


# ------------------------------------------------------------------ exits
def _setup_holding(b, tier, sym, qty, cost, stop=None, target=None, time_limit=None, trail=None):
    acct = b.accounts[tier]
    h = Holding(sym, "etf", [Lot(qty, cost, date(2015, 12, 1))], setup="M2_base_breakout", stop=stop,
                target=target, time_limit=time_limit, trail_atr=trail, entry_date=date(2015, 12, 1),
                initial_risk=(cost - (stop or cost)) * qty)
    acct.holdings[sym] = h
    return acct, h


def _equity_start(b, d):
    b._deposit(d, {t.value: 0.0 for t in TierName})


def _bar_on(b, sym, d, o, h, l, c):
    b.prices[sym].loc[pd.Timestamp(d), ["open", "high", "low", "close", "close_adj"]] = [o, h, l, c, c]


def test_stop_gap_fills_at_open(lim, uni, bt):
    b = make(lim, uni, bt)
    d = date(2016, 1, 5)
    acct, _ = _setup_holding(b, TierName.MEDIUM, "RSP", 10, 100.0, stop=95.0)
    _bar_on(b, "RSP", d, 90, 92, 89, 91)
    b._manage_intraday(d)
    assert "RSP" not in acct.holdings
    sell = b.fills[-1]
    assert sell.price == pytest.approx(90 * (1 - bt.costs.slippage_bps["etf"] / 1e4))
    assert b.trades[-1].r_multiple < -1                        # gapped through: worse than -1R


def test_stop_touched_intraday_fills_at_stop(lim, uni, bt):
    b = make(lim, uni, bt)
    d = date(2016, 1, 5)
    acct, _ = _setup_holding(b, TierName.MEDIUM, "RSP", 10, 100.0, stop=95.0)
    _bar_on(b, "RSP", d, 99, 100, 94, 96)
    b._manage_intraday(d)
    assert b.fills[-1].price == pytest.approx(95 * (1 - bt.costs.slippage_bps["etf"] / 1e4))
    assert b.trades[-1].r_multiple == pytest.approx(-1, abs=0.02)


def test_target_sells_half_then_trails(lim, uni, bt):
    b = make(lim, uni, bt)
    d = date(2016, 1, 5)
    _equity_start(b, d)
    acct, h = _setup_holding(b, TierName.MEDIUM, "RSP", 10, 100.0, stop=95.0, target=110.0, trail=3.0)
    _bar_on(b, "RSP", d, 105, 111, 104, 110)
    b._manage_intraday(d)
    assert h.qty == 5 and h.half_taken
    b._after_close(d, "benign", False, False, False)
    assert h.stop > 95.0                                       # chandelier trail ratchets up


def test_time_limit_exit(lim, uni, bt):
    b = make(lim, uni, bt)
    d = date(2016, 1, 5)
    _equity_start(b, d)
    _setup_holding(b, TierName.MEDIUM, "RSP", 10, 100.0, stop=80.0, time_limit=1)
    b._after_close(d, "hostile", False, False, False)
    assert any(o.symbol == "RSP" and o.side == "sell" and o.reason == "time limit" for o in b.pending)


# ------------------------------------------------------------------ halts / kills
def test_high_kill_switch_flattens(lim, uni, bt):
    b = make(lim, uni, bt)
    d0, d1 = date(2016, 1, 4), date(2016, 1, 5)
    _equity_start(b, d0)
    acct = b.accounts[TierName.HIGH]
    _setup_holding(b, TierName.HIGH, "QQQ", math.floor(acct.cash / 100), 100.0, stop=50.0)
    acct.cash -= acct.holdings["QQQ"].qty * 100
    _bar_on(b, "QQQ", d0, 100, 100, 100, 100)
    b._after_close(d0, "benign", False, False, False)
    _bar_on(b, "QQQ", d1, 60, 60, 60, 60)                      # -40% drawdown
    b._after_close(d1, "benign", False, False, False)
    assert acct.status == TierStatus.KILLED
    assert any(o.tier == TierName.HIGH and o.side == "sell" and o.reason == "kill switch" for o in b.pending)


def test_medium_halt_blocks_new_entries(lim, uni, bt):
    b = make(lim, uni, bt)
    d0, d1 = date(2016, 1, 4), date(2016, 1, 5)
    _equity_start(b, d0)
    acct = b.accounts[TierName.MEDIUM]
    _setup_holding(b, TierName.MEDIUM, "RSP", math.floor(acct.cash / 100), 100.0, stop=10.0)
    acct.cash -= acct.holdings["RSP"].qty * 100
    _bar_on(b, "RSP", d0, 100, 100, 100, 100)
    b._after_close(d0, "benign", False, False, False)
    _bar_on(b, "RSP", d1, 75, 75, 75, 75)
    b._after_close(d1, "benign", False, False, False)
    assert acct.status == TierStatus.HALTED
    n = len(b.pending)
    b._run_scanners(d1, "hostile")
    assert not [o for o in b.pending[n:] if o.tier == TierName.MEDIUM]


# ------------------------------------------------------------------ accounting
def test_highest_cost_lots_sold_first_and_terms(lim, uni, bt):
    b = make(lim, uni, bt)
    acct = b.accounts[TierName.LOW]
    acct.holdings["VTI"] = Holding("VTI", "etf", [Lot(10, 80.0, date(2014, 1, 2)), Lot(10, 120.0, date(2015, 11, 2))])
    b._sell(acct, "VTI", 10, 100.0, date(2016, 1, 5), "test")
    left = acct.holdings["VTI"].lots
    assert len(left) == 1 and left[0].cost == 80.0
    g = b.realized[-1]
    assert g.term == "short" and g.gain < 0                    # sold the 120 lot at a loss
    b._sell(acct, "VTI", 10, 100.0, date(2016, 1, 5), "test")
    assert b.realized[-1].term == "long" and b.realized[-1].gain > 0


def test_no_margin_buy_cut_to_cash(lim, uni, bt):
    b = make(lim, uni, bt)
    acct = b.accounts[TierName.LOW]
    acct.cash = 1000.0
    got = b._buy(acct, "VTI", 50, 100.0, date(2016, 1, 5), "test", "etf")
    assert got == 9 and acct.cash >= 0


# ------------------------------------------------------------------ proxies
def test_splice_joins_without_a_jump():
    young_idx = IDX[IDX >= "2015-06-01"]
    proxy = bars(walk(2))
    target = bars(walk(3, idx=young_idx) * 0.4, idx=young_idx)
    out = splice(target, proxy)
    assert out.index[0] == IDX[0] and out.index.is_monotonic_increasing
    pre = out[out.index < young_idx[0]]["close_adj"]
    pr = proxy["close_adj"]
    # returns before inception are the proxy's returns
    assert np.allclose(pre.pct_change().dropna(), pr[pr.index < young_idx[0]].pct_change().dropna())
    # and the join is continuous: the last proxy day -> first real day return equals the proxy's
    j = out.index.get_loc(young_idx[0])
    assert out["close_adj"].iloc[j] / out["close_adj"].iloc[j - 1] == pytest.approx(
        pr.loc[young_idx[0]] / pr.iloc[pr.index.get_loc(young_idx[0]) - 1])
    assert coverage(out, target, IDX[0], IDX[-1]) == pytest.approx(len(young_idx) / len(IDX))


def test_tbill_index_accrues_yield():
    y = pd.Series(5.0, index=IDX)
    t = tbill_index(y, IDX)
    yr = t["close_adj"].iloc[252] / t["close_adj"].iloc[0] - 1
    assert yr == pytest.approx(0.05, abs=0.001)


def test_build_chain_and_provenance():
    young = IDX[IDX >= "2016-01-04"]
    prices = {"SGOV": bars(np.full(len(young), 100.0), idx=young),
              "BIL": bars(np.full(len(IDX[IDX >= "2015-06-01"]), 90.0), idx=IDX[IDX >= "2015-06-01"])}
    out, notes = build(prices, {"SGOV": ["BIL", "TBILL"]}, pd.Series(2.0, index=IDX), IDX)
    assert out["SGOV"].index[0] == IDX[0]
    assert "BIL -> TBILL" in notes["SGOV"] and "real since 2016-01-04" in notes["SGOV"]


# ------------------------------------------------------------------ metrics
def test_perf_known_series():
    uv = pd.Series([1.0, 1.1, 0.99, 1.21], index=pd.bdate_range("2020-01-01", periods=4))
    p = perf(uv)
    assert p["total_return"] == pytest.approx(0.21)
    assert p["max_drawdown"] == pytest.approx(0.1)


def test_trade_stats():
    from trader.backtest.engine import ClosedTrade
    d = date(2020, 1, 1)
    ts = [ClosedTrade("MEDIUM", "M1", "X", d, d, 200, 2.0, 5), ClosedTrade("MEDIUM", "M1", "Y", d, d, -100, -1.0, 3)]
    s = trade_stats(ts)
    assert s["win_rate"] == 0.5 and s["expectancy_r"] == 0.5 and s["profit_factor"] == 2.0


def test_full_report_renders(lim, uni, bt):
    p = universe_prices(lim)
    res = make(lim, uni, bt, p).run(START, END)
    rep = report(res, p)
    md = to_markdown(rep)
    for k in ("LOW", "MEDIUM", "HIGH", "TOTAL", "Not modeled"):
        assert k in md
    assert rep["tiers"]["TOTAL"]["contributions"] == res.contributions[TOTAL]


def test_idle_cash_earns_tbill_without_lookahead(lim, uni, bt):
    p = universe_prices(lim, flat=True)
    y = pd.Series(5.0, index=IDX)
    y[y.index >= "2016-03-01"] = 50.0                         # a future spike must not leak back
    b = make(lim, uni, bt, p, tbill_yield=y)
    res = b.run(START, date(2016, 2, 29))
    assert res.interest > 0
    assert res.interest < 0.05 * res.contributions[TOTAL] * 2 / 12   # ~5% annual, two months, generous bound
    off = make(lim, uni, bt.model_copy(update={"cash_earns_tbill": False}), p, tbill_yield=y).run(START, date(2016, 2, 29))
    assert off.interest == 0
    assert res.equity[TOTAL][-1] > off.equity[TOTAL][-1]
