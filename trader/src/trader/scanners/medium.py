"""MEDIUM tier setups (approved rules).

M1 trend pullback   close > SMA50 > SMA200, 6-month RS top 30%, a low touched the
                    20-day EMA in the last few days. Entry: reclaim of today's high.
                    Stop: lower of 2xATR and the 10-day swing low, at least 1.5xATR.
M2 base breakout    7+ week base no deeper than 25%; close above the base high on
                    volume >= 1.5x the 50-day average. Stop: the closer of the base
                    midpoint and 2xATR, at least 1.5xATR below entry.
M3 commodity        >= 2 of: curve backwardation rising, commercials at a 3-year
                    positioning extreme, inventories > 1 SD below seasonal norm,
                    weather/NDVI anomaly. Plus trend confirmation (close > SMA50).
M4 inverse hedge    1x inverse ETF, only in a hostile regime, only when its index is
                    below its 200-day average.
All: target 2R (take half), then a 3xATR chandelier trail. Sizing via the risk
engine's own sizing functions, so a candidate never exceeds what the engine allows.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd

from trader import indicators as ind
from trader.config import Limits, TierName
from trader.data.sources.cftc import net_positioning_percentile
from trader.models import PortfolioState
from trader.risk.sizing import atr_stop
from trader.scanners.common import Candidate, SymbolInfo, Universe, size_stock, upto

TIER = TierName.MEDIUM


def passes_universe(limits: Limits, info: SymbolInfo, df: pd.DataFrame) -> tuple[bool, str]:
    u = limits.tiers.MEDIUM.universe
    px = float(df["close"].iloc[-1])
    if px < u.min_price:
        return False, f"price {px:.2f} < {u.min_price}"
    adv = ind.adv_usd(df)
    if adv < u.min_adv_usd:
        return False, f"ADV ${adv:,.0f} < ${u.min_adv_usd:,.0f}"
    if info.kind == "stock" and (info.market_cap is None or info.market_cap < u.min_market_cap_usd):
        return False, "market cap below floor or unknown"
    return True, ""


def earnings_hold_ok(limits: Limits, position_value: float, gap_p90: float, tier_equity: float) -> bool:
    """Hold through earnings only if a 90th-percentile historical gap costs <= 1.5% of the tier."""
    return position_value * abs(gap_p90) <= tier_equity * limits.tiers.MEDIUM.earnings_hold_max_gap_loss


def _finish(limits, state, setup, info: SymbolInfo, df, entry, stop, trigger, signals, extra_notes=()):
    rules = limits.tiers.MEDIUM.setups[setup]
    a = float(ind.atr(df).iloc[-1])
    size = size_stock(limits, state, TIER, entry, stop)
    if size.shares <= 0:
        return None
    risk_per_share = entry - stop
    target = round(entry + rules.target_r * risk_per_share, 2)
    return Candidate(
        tier=TIER, setup=setup, symbol=info.symbol,
        instrument="inverse_etf" if info.kind == "inverse_etf" else info.kind,
        entry=round(entry, 2), stop=round(stop, 2), target=target, quantity=size.shares,
        time_limit_days=rules.time_limit_days, entry_trigger=trigger,
        invalidation=f"Daily close below {stop:.2f} (stop) or {rules.time_limit_days} trading days without target",
        size_math=size.math,
        exit_plan=(f"Sell half at {target:.2f} ({rules.target_r:g}R); trail the rest with a "
                   f"{rules.trail_atr:g}xATR chandelier stop"),
        signals={**signals, "atr20": round(a, 4)}, themes=list(info.themes), sector=info.sector,
        earnings_date=info.earnings_date, notes=list(extra_notes))


# ------------------------------------------------------------------ M1
def scan_m1(limits: Limits, uni: Universe, state: PortfolioState, info: SymbolInfo, df: pd.DataFrame,
            rs_percentile: float) -> Candidate | None:
    p, rules = uni.params, limits.tiers.MEDIUM.setups["M1_trend_pullback"]
    if len(df) < 220:
        return None
    c = df["close"]
    s50, s200, e20 = ind.sma(c, 50).iloc[-1], ind.sma(c, 200).iloc[-1], ind.ema(c, 20)
    if not (c.iloc[-1] > s50 > s200) or rs_percentile < p.rs_min_percentile:
        return None
    recent = df.iloc[-p.pullback_lookback_days:]
    touched = (recent["low"] <= e20.iloc[-p.pullback_lookback_days:] * 1.0).any()
    if not touched or c.iloc[-1] < e20.iloc[-1] * 0.98:
        return None
    a = float(ind.atr(df).iloc[-1])
    entry = float(df["high"].iloc[-1]) + 0.01
    swing = float(df["low"].iloc[-p.swing_low_days:].min())
    stop = atr_stop(entry, a, rules.stop_atr, rules.min_stop_atr, swing_low=swing)
    if (entry - stop) / a > p.max_stop_atr:
        return None
    return _finish(limits, state, "M1_trend_pullback", info, df, entry, stop,
                   f"Buy only if price trades above {entry:.2f} (today's high); limit order, no chasing past +0.5%",
                   {"close": float(c.iloc[-1]), "sma50": float(s50), "sma200": float(s200),
                    "ema20": float(e20.iloc[-1]), "rs_percentile": round(rs_percentile, 1),
                    "swing_low": swing})


# ------------------------------------------------------------------ M2
def find_base(df: pd.DataFrame, min_days: int, max_depth: float) -> tuple[int, float, float] | None:
    """Longest window (>= min_days, ending yesterday) whose depth is within max_depth.
    Returns (length, base_high, base_low)."""
    hi_arr = df["high"].to_numpy(float)[:-1][::-1]        # yesterday first
    lo_arr = df["low"].to_numpy(float)[:-1][::-1]
    run_hi, run_lo = np.maximum.accumulate(hi_arr), np.minimum.accumulate(lo_arr)
    best = None
    for n in range(min_days, min(len(hi_arr), 260) + 1, 5):
        hi, lo = float(run_hi[n - 1]), float(run_lo[n - 1])
        if (hi - lo) / hi <= max_depth:
            best = (n, hi, lo)
        else:
            break
    return best


def scan_m2(limits: Limits, uni: Universe, state: PortfolioState, info: SymbolInfo,
            df: pd.DataFrame) -> Candidate | None:
    p, rules = uni.params, limits.tiers.MEDIUM.setups["M2_base_breakout"]
    if len(df) < max(60, p.base_min_days + 2):
        return None
    close, vol = float(df["close"].iloc[-1]), float(df["volume"].iloc[-1])
    avg_vol = float(df["volume"].iloc[-51:-1].mean())
    if vol < p.breakout_volume_mult * avg_vol or close <= float(df["high"].iloc[-p.base_min_days - 1:-1].max()):
        return None                                       # cheap checks first: no breakout today
    base = find_base(df, p.base_min_days, p.base_max_depth)
    if base is None:
        return None
    n, hi, lo = base
    close, vol = float(df["close"].iloc[-1]), float(df["volume"].iloc[-1])
    avg_vol = float(df["volume"].iloc[-51:-1].mean())
    if close <= hi or vol < p.breakout_volume_mult * avg_vol:
        return None
    a = float(ind.atr(df).iloc[-1])
    entry = close
    mid = (hi + lo) / 2
    stop = max(mid, entry - rules.stop_atr * a)          # the closer of the two
    stop = min(stop, entry - rules.min_stop_atr * a)     # but never tighter than 1.5xATR
    return _finish(limits, state, "M2_base_breakout", info, df, entry, stop,
                   f"Breakout confirmed at close {close:.2f} above base high {hi:.2f}; "
                   f"buy limit near {entry:.2f}, cancel if price falls back below {hi:.2f}",
                   {"base_days": n, "base_high": hi, "base_low": lo, "depth": round((hi - lo) / hi, 4),
                    "volume_vs_avg": round(vol / avg_vol, 2)})


# ------------------------------------------------------------------ M3
def inventory_z(series: pd.Series, asof: date, years: int = 5) -> float | None:
    """Latest weekly value vs the same week (+/- 1) in the prior `years` years."""
    s = series.dropna()
    s = s[s.index <= pd.Timestamp(asof)]
    if s.empty:
        return None
    last_d, last_v = s.index[-1], float(s.iloc[-1])
    wk = last_d.isocalendar().week
    past = s[(s.index.year >= last_d.year - years) & (s.index.year < last_d.year)]
    weeks = past.index.isocalendar().week
    near = past[(abs(weeks - wk) <= 1) | (abs(weeks - wk) >= 51)]
    if len(near) < years * 2 or near.std() == 0:
        return None
    return (last_v - float(near.mean())) / float(near.std())


def commodity_signals(uni: Universe, name: str, cot: pd.DataFrame | None,
                      inventories: dict[str, pd.Series], asof: date,
                      curve_backwardation_rising: bool | None = None,
                      weather_anomaly: bool | None = None) -> dict:
    """Each signal is True / False / None (None = data not available, counts as not met)."""
    p, com = uni.params, uni.commodities[name]
    out: dict = {"curve": curve_backwardation_rising, "weather": weather_anomaly}
    if cot is not None and len(cot) >= p.cot_window_weeks // 2:
        pct = net_positioning_percentile(cot[cot.index <= pd.Timestamp(asof)], "prod", p.cot_window_weeks)
        last = pct.dropna()
        out["cot_percentile"] = float(last.iloc[-1]) if len(last) else None
        out["cot"] = None if out["cot_percentile"] is None else out["cot_percentile"] >= p.cot_extreme_high
    else:
        out["cot"], out["cot_percentile"] = None, None
    zs = {k: inventory_z(inventories[k], asof) for k in com.inventories if k in inventories}
    zs = {k: v for k, v in zs.items() if v is not None}
    out["inventory_z"] = {k: round(v, 2) for k, v in zs.items()}
    if zs:
        bullish = (lambda z: z <= -p.inventory_z) if com.inventory_bullish == "low" else (lambda z: z >= p.inventory_z)
        out["inventory"] = any(bullish(z) for z in zs.values())
    else:
        out["inventory"] = None
    out["count"] = sum(1 for k in ("curve", "cot", "inventory", "weather") if out.get(k) is True)
    return out


def scan_m3(limits: Limits, uni: Universe, state: PortfolioState, name: str, info: SymbolInfo,
            df: pd.DataFrame, signals: dict) -> Candidate | None:
    rules = limits.tiers.MEDIUM.setups["M3_commodity_fundamental"]
    if signals["count"] < uni.params.m3_min_signals or len(df) < 60:
        return None
    c = df["close"]
    s50 = float(ind.sma(c, 50).iloc[-1])
    if c.iloc[-1] <= s50:
        return None                                   # no knife-catching
    a = float(ind.atr(df).iloc[-1])
    entry = float(c.iloc[-1])
    stop = atr_stop(entry, a, rules.stop_atr, rules.min_stop_atr)
    themes = sorted(set(info.themes) | set(uni.commodities[name].tags))
    info = SymbolInfo(info.symbol, info.kind, info.sector, info.market_cap, tuple(themes), info.earnings_date)
    return _finish(limits, state, "M3_commodity_fundamental", info, df, entry, stop,
                   f"Limit near {entry:.2f}; {signals['count']} fundamental signals + close above SMA50 {s50:.2f}",
                   {"commodity": name, **signals, "sma50": s50})


# ------------------------------------------------------------------ M4
def scan_m4(limits: Limits, uni: Universe, state: PortfolioState, info: SymbolInfo, df: pd.DataFrame,
            index_df: pd.DataFrame) -> Candidate | None:
    rules = limits.tiers.MEDIUM.setups["M4_inverse_hedge"]
    if state.regime != "hostile" or info.kind != "inverse_etf" or len(index_df) < 200 or len(df) < 30:
        return None
    ic = index_df["close"]
    if ic.iloc[-1] >= ind.sma(ic, 200).iloc[-1]:
        return None
    a = float(ind.atr(df).iloc[-1])
    entry = float(df["close"].iloc[-1])
    stop = atr_stop(entry, a, rules.stop_atr, rules.min_stop_atr)
    if not info.themes:                  # a hedge still needs a theme so caps and the journal see it
        info = replace(info, themes=("hedge_index",))
    return _finish(limits, state, "M4_inverse_hedge", info, df, entry, stop,
                   f"Hostile regime and {uni.index_hedges[info.symbol]} below its 200-day average; limit near {entry:.2f}",
                   {"index": uni.index_hedges[info.symbol], "index_close": float(ic.iloc[-1]),
                    "index_sma200": float(ind.sma(ic, 200).iloc[-1])},
                   [f"1x inverse ETF; review daily, max {rules.time_limit_days} days"])


# ------------------------------------------------------------------ orchestrator
def scan_medium(limits: Limits, uni: Universe, state: PortfolioState, asof: date,
                prices: dict[str, pd.DataFrame], infos: dict[str, SymbolInfo],
                cot: dict[str, pd.DataFrame] | None = None,
                inventories: dict[str, pd.Series] | None = None) -> tuple[list[Candidate], list[str]]:
    """Run every MEDIUM setup. Returns (candidates, skipped-with-reason log)."""
    cands: list[Candidate] = []
    log: list[str] = []
    frames = {s: upto(df, asof) for s, df in prices.items()}
    rs = ind.percentile_ranks({s: ind.total_return(df, uni.params.rs_lookback_days)
                               for s, df in frames.items() if s in infos and infos[s].kind == "stock"})
    held = {p.symbol for p in state.tiers[TIER].positions}
    for sym, df in frames.items():
        info = infos.get(sym)
        if info is None or sym in held or len(df) < 30:
            continue
        ok, why = passes_universe(limits, info, df)
        if not ok:
            log.append(f"{sym}: {why}")
            continue
        if info.kind == "stock" and info.earnings_date is None:
            log.append(f"{sym}: earnings date unknown (fail closed)")
            continue
        if info.kind == "stock":
            for c in (scan_m1(limits, uni, state, info, df, rs.get(sym, 0.0)), scan_m2(limits, uni, state, info, df)):
                if c:
                    cands.append(c)
        elif info.kind == "inverse_etf" and sym in uni.index_hedges and uni.index_hedges[sym] in frames:
            c = scan_m4(limits, uni, state, info, df, frames[uni.index_hedges[sym]])
            if c:
                cands.append(c)
        elif info.kind == "etf":
            c = scan_m2(limits, uni, state, info, df)
            if c:
                cands.append(c)
    for name, com in uni.commodities.items():
        sig = commodity_signals(uni, name, (cot or {}).get(com.cot), inventories or {}, asof)
        for sym in com.instruments:
            if sym in frames and sym in infos and sym not in held:
                ok, why = passes_universe(limits, infos[sym], frames[sym])
                c = scan_m3(limits, uni, state, name, infos[sym], frames[sym], sig) if ok else None
                if c:
                    cands.append(c)
    return cands, log
