"""Position sizing. Pure functions; every result carries its math as text."""
from __future__ import annotations

import math
from dataclasses import dataclass

from trader.config import Limits, TierName
from trader.models import PortfolioState, TierState


@dataclass(frozen=True)
class SizeResult:
    shares: int
    risk_dollars: float
    position_dollars: float
    binding: str          # "risk" | "concentration" | "zero"
    math: str


def allowed_risk_pct(limits: Limits, tier: TierState, state: PortfolioState) -> tuple[float, list[str]]:
    """Risk per trade allowed right now, after every automatic reduction.

    Reductions only ever lower risk; nothing in here can raise it above the
    configured base (no sizing up after losses).
    """
    cfg = limits.tier(tier.name)
    notes: list[str] = []
    if tier.name == TierName.LOW:
        return 0.0, ["LOW tier sizes by sleeve weight, not risk per trade"]

    base = cfg.risk_per_trade
    if tier.name == TierName.MEDIUM:
        if state.rollout_phase == 3:
            base = min(base, cfg.phase3_half_size.risk_per_trade)
            notes.append(f"Phase 3 half size -> {base:.2%}")
        if tier.drawdown >= cfg.drawdown_size_cut.at - 1e-9:
            base = min(base, cfg.drawdown_size_cut.risk_per_trade)
            notes.append(f"drawdown {tier.drawdown:.1%} >= {cfg.drawdown_size_cut.at:.0%} -> {base:.2%}")
    if tier.name == TierName.HIGH and tier.daily_loss_breached_prev_day:
        base *= cfg.daily_loss_next_day_risk_factor
        notes.append(f"daily loss limit hit yesterday -> x{cfg.daily_loss_next_day_risk_factor}")

    mult = limits.regime.multipliers[state.regime]
    if mult != 1.0:
        notes.append(f"regime {state.regime} -> x{mult}")
    return base * mult, notes


def max_position_pct(limits: Limits, tier: TierState, state: PortfolioState) -> float:
    cfg = limits.tier(tier.name)
    pct = cfg.max_position_pct
    if tier.name == TierName.MEDIUM and state.rollout_phase == 3:
        pct = min(pct, cfg.phase3_half_size.max_position_pct)
    return pct


def size_position(equity: float, risk_pct: float, entry: float, stop: float,
                  max_pos_pct: float) -> SizeResult:
    if entry <= 0 or stop <= 0 or stop >= entry or risk_pct <= 0 or equity <= 0:
        return SizeResult(0, 0.0, 0.0, "zero", "invalid inputs or zero risk budget -> 0 shares")
    risk_budget = equity * risk_pct
    per_share = entry - stop
    by_risk = math.floor(risk_budget / per_share)
    by_cap = math.floor(equity * max_pos_pct / entry)
    shares = max(0, min(by_risk, by_cap))
    binding = "risk" if by_risk <= by_cap else "concentration"
    text = (
        f"risk budget = ${equity:,.2f} x {risk_pct:.2%} = ${risk_budget:,.2f}; "
        f"risk/share = {entry:.2f} - {stop:.2f} = {per_share:.2f}; "
        f"by risk = floor({risk_budget:,.2f}/{per_share:.2f}) = {by_risk}; "
        f"by cap = floor(${equity:,.2f} x {max_pos_pct:.0%} / {entry:.2f}) = {by_cap}; "
        f"shares = {shares} ({binding} binds); "
        f"actual risk = ${shares * per_share:,.2f}, position = ${shares * entry:,.2f}"
    )
    return SizeResult(shares, shares * per_share, shares * entry, binding, text)


def atr_stop(entry: float, atr: float, stop_atr: float, min_stop_atr: float,
             swing_low: float | None = None) -> float:
    """Lower of ATR stop and swing low, but never tighter than min_stop_atr."""
    stop = entry - stop_atr * atr
    if swing_low is not None:
        stop = min(stop, swing_low)
    return min(stop, entry - min_stop_atr * atr)
