"""LOW tier engine (approved rules).

- Sleeves: VTI 20, RSP 10, VXUS 15, IEF 15, SCHZ 10, SCHP 5, GLDM 10, DBMF 10, SGOV 5.
- Trend filter (equity sleeves only), evaluated on the month-end close:
    close < SMA200 x (1 - band)  -> reduced (half weight)
    close > SMA200 x (1 + band)  -> full
    inside the band              -> unchanged (hysteresis)
  Mid-month, only the emergency rule applies: close < SMA200 x (1 - 8%) -> reduced.
  Mid-month never restores full weight.
- Freed weight goes to the cash sleeve (SGOV).
- Drawdown >= 10%: every equity sleeve goes to half weight and stays there until
  you approve AND every equity sleeve is back above its trend band.
- New cash buys the most underweight sleeves first (no selling).
- Quarterly: selling only for sleeves outside +/-25% (relative) of target.
- Every sell is tagged with its estimated taxable gain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

from trader.config import Limits, TierName
from trader.models import Ticket

FULL, REDUCED = "full", "reduced"


# ------------------------------------------------------------------ state
@dataclass
class LowState:
    trend: dict[str, str] = field(default_factory=dict)     # equity sleeve -> full | reduced
    derisk: bool = False
    derisk_since: date | None = None

    def as_dict(self) -> dict:
        return {"trend": dict(self.trend), "derisk": self.derisk,
                "derisk_since": self.derisk_since.isoformat() if self.derisk_since else None}


@dataclass(frozen=True)
class TrendChange:
    symbol: str
    old: str | None
    new: str
    reason: str


def is_last_weekday_of_month(d: date) -> bool:
    """Month-end evaluation day. NYSE holidays are handled by the scheduler, which
    passes month_end=True on the last trading day if this weekday is a holiday."""
    nxt = np.busday_offset(np.datetime64(d), 1, roll="forward").astype(object)
    return nxt.month != d.month


def is_quarter_end(d: date) -> bool:
    return d.month in (3, 6, 9, 12) and is_last_weekday_of_month(d)


# ------------------------------------------------------------------ trend filter
def evaluate_trend(limits: Limits, prev: dict[str, str], closes: dict[str, pd.Series], asof: date,
                   month_end: bool) -> tuple[dict[str, str], list[TrendChange]]:
    cfg = limits.tiers.LOW
    tf = cfg.trend_filter
    new, changes = dict(prev), []
    for sym, sleeve in cfg.sleeves.items():
        if sleeve.kind != tf.applies_to_kind:
            continue
        s = closes.get(sym)
        if s is None:
            raise ValueError(f"no prices for LOW equity sleeve {sym}")
        s = s.dropna()
        s = s[s.index <= pd.Timestamp(asof)]
        if len(s) < tf.sma_days:
            raise ValueError(f"{sym}: need {tf.sma_days} closes for the trend filter, have {len(s)}")
        px, sma = float(s.iloc[-1]), float(s.iloc[-tf.sma_days:].mean())
        dev = px / sma - 1
        old = prev.get(sym)
        state = old
        if month_end:
            if dev < -tf.band:
                state = REDUCED
            elif dev > tf.band:
                state = FULL
            elif old is None:
                state = REDUCED          # first evaluation inside the band: start conservative
        elif dev < -tf.emergency_below_sma:
            state = REDUCED
        elif old is None:
            state = FULL if dev > tf.band else REDUCED
        if state != old:
            why = ("month-end" if month_end else "emergency" if dev < -tf.emergency_below_sma else "initial")
            changes.append(TrendChange(sym, old, state,
                                       f"{why}: close {px:.2f} is {dev:+.1%} vs {tf.sma_days}d SMA {sma:.2f}"))
        new[sym] = state
    return new, changes


# ------------------------------------------------------------------ targets
def target_weights(limits: Limits, state: LowState) -> dict[str, float]:
    cfg = limits.tiers.LOW
    tf = cfg.trend_filter
    w: dict[str, float] = {}
    freed = 0.0
    cash_sleeve = next(s for s, v in cfg.sleeves.items() if v.kind == "cash")
    for sym, sl in cfg.sleeves.items():
        if sl.kind == tf.applies_to_kind and (state.derisk or state.trend.get(sym, REDUCED) == REDUCED):
            w[sym] = sl.weight * tf.reduced_weight_factor
            freed += sl.weight - w[sym]
        else:
            w[sym] = sl.weight
    w[cash_sleeve] += freed
    return w


# ------------------------------------------------------------------ plans
@dataclass(frozen=True)
class Holding:
    quantity: float
    price: float
    avg_cost: float

    @property
    def value(self) -> float:
        return self.quantity * self.price


@dataclass(frozen=True)
class Order:
    symbol: str
    side: str            # buy | sell
    shares: int
    price: float
    reason: str
    est_gain: float = 0.0

    @property
    def value(self) -> float:
        return self.shares * self.price


@dataclass
class Plan:
    mode: str
    orders: list[Order]
    equity: float
    cash_after: float
    weights_after: dict[str, float]
    tax_flags: list[str]
    notes: list[str] = field(default_factory=list)


def _equity(holdings: dict[str, Holding], cash: float) -> float:
    return cash + sum(h.value for h in holdings.values())


def plan_trades(limits: Limits, targets: dict[str, float], holdings: dict[str, Holding],
                prices: dict[str, float], cash: float, sell_scope: set[str], buy_scope: set[str],
                mode: str, min_trade: float = 25.0) -> Plan:
    """Sell overweight sleeves in `sell_scope` to target, then buy underweight sleeves in
    `buy_scope` in order of dollar shortfall, using cash + proceeds. Whole shares only."""
    cfg = limits.tiers.LOW
    equity = _equity(holdings, cash)
    if equity <= 0:
        raise ValueError("LOW tier has no equity")
    for s in set(targets):
        if s not in prices or prices[s] <= 0:
            raise ValueError(f"no valid price for {s}")
    cur = {s: holdings.get(s, Holding(0, prices[s], prices[s])).quantity * prices[s] for s in targets}
    orders: list[Order] = []
    tax: list[str] = []

    for s in sorted(sell_scope):
        excess = cur[s] - targets[s] * equity
        shares = min(math.floor(excess / prices[s]), int(holdings.get(s, Holding(0, 0, 0)).quantity))
        if shares > 0 and shares * prices[s] >= min_trade:
            h = holdings[s]
            gain = (prices[s] - h.avg_cost) * shares
            orders.append(Order(s, "sell", shares, prices[s], f"{s} above target", gain))
            if gain > 0:
                tax.append(f"{s}: selling {shares} sh realizes ~${gain:,.2f} gain (lot detail needed for ST/LT)")
            cur[s] -= shares * prices[s]
            cash += shares * prices[s]

    floor_cash = cfg.min_cash * equity
    shortfalls = {s: targets[s] * equity - cur[s] for s in buy_scope if targets[s] * equity - cur[s] > 0}
    budget = cash
    # most underweight first, by dollar shortfall
    for s in sorted(shortfalls, key=lambda k: -shortfalls[k]):
        is_cash_like = s in cfg.cash_equivalents
        cash_like_now = cash + sum(cur[c] for c in cfg.cash_equivalents if c in cur)
        # a non-cash buy may not take cash + T-bills below the floor
        room = budget if is_cash_like else min(budget, cash_like_now - floor_cash)
        spend = min(shortfalls[s], max(0.0, room))
        shares = math.floor(spend / prices[s])
        if shares > 0 and shares * prices[s] >= min_trade:
            orders.append(Order(s, "buy", shares, prices[s], f"{s} below target"))
            cur[s] += shares * prices[s]
            budget -= shares * prices[s]
            cash -= shares * prices[s]

    weights = {s: cur[s] / equity for s in cur}
    notes = []
    cash_like = cash + sum(cur[c] for c in cfg.cash_equivalents if c in cur)
    if cash_like + 1e-6 < floor_cash:
        notes.append(f"cash + T-bills ${cash_like:,.2f} below the {cfg.min_cash:.0%} floor; buy SGOV first")
    return Plan(mode, orders, equity, cash, weights, tax, notes)


def contribution_plan(limits, state: LowState, holdings, prices, cash) -> Plan:
    t = target_weights(limits, state)
    return plan_trades(limits, t, holdings, prices, cash, set(), set(t), "contribution")


def trend_plan(limits, state: LowState, changes: list[TrendChange], holdings, prices, cash,
               mode="trend") -> Plan:
    t = target_weights(limits, state)
    cfg = limits.tiers.LOW
    cash_sleeves = {s for s, v in cfg.sleeves.items() if v.kind == "cash"}
    scope = {c.symbol for c in changes} | cash_sleeves
    return plan_trades(limits, t, holdings, prices, cash, scope, scope, mode)


def band_plan(limits, state: LowState, holdings, prices, cash) -> Plan:
    t = target_weights(limits, state)
    band = limits.tiers.LOW.sleeve_rebalance_relative_band
    eq = _equity(holdings, cash)
    out = {s for s in t if t[s] > 0 and abs((holdings.get(s, Holding(0, 1, 1)).quantity * prices[s] / eq) / t[s] - 1) > band}
    p = plan_trades(limits, t, holdings, prices, cash, out, set(t), "band")
    p.notes.append(f"out of band: {sorted(out) or 'none'}")
    return p


# ------------------------------------------------------------------ daily run
@dataclass
class LowDecision:
    asof: date
    state: LowState
    changes: list[TrendChange]
    plans: list[Plan]
    alerts: list[str]


def run_daily(limits: Limits, asof: date, prev: LowState, closes: dict[str, pd.Series],
              holdings: dict[str, Holding], cash: float, drawdown: float, month_end: bool,
              quarter_end: bool) -> LowDecision:
    cfg = limits.tiers.LOW
    prices = {s: float(closes[s].dropna()[closes[s].dropna().index <= pd.Timestamp(asof)].iloc[-1])
              for s in cfg.sleeves}
    trend, changes = evaluate_trend(limits, prev.trend, closes, asof, month_end)
    state = LowState(trend, prev.derisk, prev.derisk_since)
    alerts: list[str] = []
    plans: list[Plan] = []

    if drawdown >= cfg.max_drawdown_derisk - 1e-9 and not state.derisk:
        state.derisk, state.derisk_since = True, asof
        alerts.append(f"LOW drawdown {drawdown:.1%} >= {cfg.max_drawdown_derisk:.0%}: equity sleeves to "
                      f"half weight. Full weight needs your approval once trends recover.")
        eq = [s for s, v in cfg.sleeves.items() if v.kind == "equity"]
        plans.append(trend_plan(limits, state, [TrendChange(s, None, REDUCED, "derisk") for s in eq],
                                holdings, prices, cash, mode="derisk"))
    elif changes:
        plans.append(trend_plan(limits, state, changes, holdings, prices, cash))
        alerts += [f"trend {c.symbol}: {c.old} -> {c.new} ({c.reason})" for c in changes]

    if quarter_end and not plans:
        bp = band_plan(limits, state, holdings, prices, cash)
        if bp.orders:
            plans.append(bp)
    for p in plans:
        alerts += [f"TAX: {t}" for t in p.tax_flags]
    return LowDecision(asof, state, changes, plans, alerts)


def clear_derisk(limits: Limits, state: LowState, approved_by_human: bool) -> LowState:
    """Full weight returns only with your approval AND every equity sleeve back on trend."""
    if not approved_by_human:
        raise PermissionError("re-risking LOW requires your approval")
    eq = [s for s, v in limits.tiers.LOW.sleeves.items() if v.kind == "equity"]
    lagging = [s for s in eq if state.trend.get(s) != FULL]
    if lagging:
        raise ValueError(f"trend filter not positive for {lagging}; stay de-risked")
    return LowState(dict(state.trend), False, None)


# ------------------------------------------------------------------ tickets
SETUP = {"contribution": "L_contribution", "trend": "L_trend_filter", "band": "L_rebalance",
         "derisk": "L_derisk"}


def plan_to_tickets(limits: Limits, plan: Plan, holdings: dict[str, Holding], created_at: datetime,
                    prefix: str = "LOW") -> list[Ticket]:
    """Sells first (they fund the buys). Mechanical tickets still state rule, size math, themes."""
    cfg = limits.tiers.LOW
    out = []
    ordered = [o for o in plan.orders if o.side == "sell"] + [o for o in plan.orders if o.side == "buy"]
    for i, o in enumerate(ordered, 1):
        held = holdings.get(o.symbol)
        if o.side == "sell":
            action = "close" if held and o.shares >= held.quantity else "reduce"
        else:
            action = "add" if held and held.quantity > 0 else "open"
        target_w = plan.weights_after.get(o.symbol, 0.0)
        out.append(Ticket(
            id=f"{prefix}-{created_at:%Y%m%d}-{plan.mode}-{i}", tier=TierName.LOW, setup=SETUP[plan.mode],
            symbol=o.symbol, instrument="etf", action=action, side=o.side, quantity=o.shares,
            entry=o.price, reference_price=o.price, themes=cfg.sleeves[o.symbol].themes,
            created_at=created_at,
            thesis=f"Rule trade ({plan.mode}): {o.reason}. Target weight after trade {target_w:.1%}.",
            counterargument="Mechanical rule; no discretionary view. Whipsaw risk is limited by the 1% band.",
            invalidation="Next scheduled LOW evaluation (month-end trend / quarter-end band check).",
            entry_trigger="Limit at mid, after 10:00 ET",
            time_limit_days=1,
            size_math=(f"{o.shares} sh x ${o.price:.2f} = ${o.value:,.2f}; tier equity ${plan.equity:,.2f}; "
                       f"weight after {target_w:.1%}"
                       + (f"; est. taxable gain ${o.est_gain:,.2f}" if o.est_gain > 0 else "")),
        ))
    return out
