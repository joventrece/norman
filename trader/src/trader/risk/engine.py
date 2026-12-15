"""Deterministic risk engine. Has veto power over every ticket.

The engine never asks the LLM anything. It returns every violated rule (not
just the first) so the journal shows exactly why a ticket was rejected.
Anything it cannot evaluate is a violation: fail closed.

Stages:
  "proposal"  - before the ticket is sent to the human for approval
  "execution" - again, immediately before the order is placed (adds TTL,
                price-move, order-window and quote-freshness checks)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np

from trader.config import Limits, TierName
from trader.models import PortfolioState, Quote, Ticket, TierState, TierStatus
from trader.risk import sizing

ET = ZoneInfo("America/New_York")
Stage = Literal["proposal", "execution"]

BULLISH_OPTION = {"long_call", "call_debit_spread"}


@dataclass(frozen=True)
class Violation:
    code: str
    message: str


@dataclass
class RiskDecision:
    approved: bool
    violations: list[Violation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def codes(self) -> set[str]:
        return {v.code for v in self.violations}


EPS = 1e-9


def _ge(a: float, b: float) -> bool:
    """a >= b with float tolerance, so a 20.0% drawdown computed as 19.9999999% still trips."""
    return a >= b - EPS


def _hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _trading_days_between(a: datetime, b) -> int:
    return int(np.busday_count(a.date(), b))


class RiskEngine:
    def __init__(self, limits: Limits):
        self.limits = limits

    # ------------------------------------------------------------ public
    def check(self, ticket: Ticket, state: PortfolioState, quote: Quote | None,
              now: datetime, stage: Stage = "proposal") -> RiskDecision:
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        v: list[Violation] = []
        notes: list[str] = []
        tier = state.tiers.get(ticket.tier)
        if tier is None:
            return RiskDecision(False, [Violation("STATE_MISSING", f"no state for tier {ticket.tier}")])

        self._check_market_data(ticket, quote, now, v)
        if stage == "execution":
            self._check_execution(ticket, quote, now, v)
        if ticket.order_type == "market":
            v.append(Violation("MARKET_ORDER", "market orders are not allowed; use limit"))

        if ticket.action == "modify_stop":
            self._check_stop_modification(ticket, tier, v)
            return RiskDecision(not v, v, notes)

        if not ticket.opens_risk:
            # Reducing / closing is always allowed (even when halted or killed)
            # as long as data is fresh and it doesn't open a short.
            if ticket.side == "sell_short":
                v.append(Violation("NO_SHORTING", "short sales are not allowed in any tier"))
            pos = tier.position(ticket.symbol)
            if pos is None or ticket.quantity > pos.quantity + 1e-9:
                v.append(Violation("REDUCE_EXCEEDS_POSITION", "cannot sell more than is held"))
            return RiskDecision(not v, v, notes)

        # ---- everything below applies only to risk-adding tickets
        self._check_ticket_complete(ticket, now, v)
        self._check_halts(ticket, tier, state, now, v)
        self._check_rollout(ticket, tier, state, v)
        self._check_instrument(ticket, tier, state, v)
        self._check_sizing(ticket, tier, state, v, notes)
        self._check_averaging_down(ticket, tier, v)
        self._check_martingale(ticket, tier, v)
        self._check_concentration(ticket, tier, state, v)
        self._check_themes(ticket, state, v)
        self._check_calendar(ticket, state, now, v)
        if _ge(state.stress_projected_loss, self.limits.portfolio.stress_test.block_loss):
            v.append(Violation("STRESS_BLOCK",
                     f"stress test projects {state.stress_projected_loss:.1%} loss "
                     f">= {self.limits.portfolio.stress_test.block_loss:.0%}; risk-adding tickets blocked"))
        return RiskDecision(not v, v, notes)

    # ------------------------------------------------------------ checks
    def _check_market_data(self, t: Ticket, q: Quote | None, now: datetime, v):
        if q is None:
            v.append(Violation("STALE_DATA", "no quote available"))
            return
        if q.symbol != t.symbol:
            v.append(Violation("STALE_DATA", f"quote is for {q.symbol}, not {t.symbol}"))
        age = (now - q.timestamp).total_seconds()
        if age > self.limits.execution.max_quote_age_seconds or age < -5:
            v.append(Violation("STALE_DATA", f"quote age {age:.0f}s exceeds limit"))
        if q.bid <= 0 or q.ask <= 0 or q.ask < q.bid:
            v.append(Violation("STALE_DATA", "invalid bid/ask"))

    def _check_execution(self, t: Ticket, q: Quote | None, now: datetime, v):
        ap = self.limits.approvals
        if now - t.created_at > timedelta(minutes=ap.ticket_ttl_minutes):
            v.append(Violation("TICKET_EXPIRED", f"ticket older than {ap.ticket_ttl_minutes} min"))
        if q is not None and q.bid > 0:
            move = abs(q.mid - t.reference_price) / t.reference_price
            if move > ap.max_price_move_from_ticket:
                v.append(Violation("PRICE_MOVED", f"price moved {move:.2%} since ticket"))
        et = now.astimezone(ET)
        if et.weekday() >= 5:
            v.append(Violation("OUTSIDE_ORDER_WINDOW", "market closed (weekend)"))
        lo, hi = _hhmm(self.limits.execution.no_orders_before_et), _hhmm(self.limits.execution.no_orders_after_et)
        if not (lo <= et.time() <= hi):
            v.append(Violation("OUTSIDE_ORDER_WINDOW", f"{et.time():%H:%M} ET outside {lo:%H:%M}-{hi:%H:%M}"))

    def _check_ticket_complete(self, t: Ticket, now: datetime, v):
        missing = []
        proc = self.limits.process
        exempt: set[str] = set()
        if t.tier == TierName.LOW and t.setup in proc.mechanical_setups:
            exempt = set(proc.mechanical_exempt_fields)
        for f in proc.ticket_required_fields:
            if f in exempt:
                continue
            if f == "probability":
                if t.probability is None or not (0 < t.probability < 1):
                    missing.append("probability (0-1 exclusive)")
            elif f == "timeframe":
                if t.timeframe is None or t.timeframe <= now.date():
                    missing.append("timeframe (future date)")
            elif f == "stop":
                # LOW sleeves have no price stop; their invalidation is the trend filter.
                if t.option is None and t.stop is None and t.tier != TierName.LOW:
                    missing.append("stop")
            elif f == "target":
                if t.target is None:
                    missing.append("target")
            elif f == "time_limit":
                if not t.time_limit_days or t.time_limit_days <= 0:
                    missing.append("time_limit")
            elif f == "themes":
                if not t.themes:
                    missing.append("themes")
            else:
                if not str(getattr(t, f, "") or "").strip():
                    missing.append(f)
        if missing:
            v.append(Violation("INCOMPLETE_TICKET", "missing/invalid: " + ", ".join(missing)))
        if proc.require_red_team and t.red_team is None and "red_team" not in exempt:
            v.append(Violation("NO_RED_TEAM", "red-team review is required"))
        if t.setup not in self._setups_for(t.tier):
            v.append(Violation("UNKNOWN_SETUP", f"setup {t.setup!r} is not defined for {t.tier.value}"))

    def _setups_for(self, tier: TierName) -> set[str]:
        if tier == TierName.LOW:
            return {"L_strategic", *self.limits.process.mechanical_setups}
        cfg = self.limits.tier(tier)
        extra = {"TAIL_HEDGE"} if tier == self.limits.portfolio.tail_hedge.funded_by else set()
        return set(cfg.setups) | extra

    def _check_halts(self, t: Ticket, tier: TierState, state: PortfolioState, now: datetime, v):
        if state.global_kill:
            v.append(Violation("GLOBAL_KILL", "global kill switch is active"))
        if tier.status in (TierStatus.HALTED, TierStatus.KILLED, TierStatus.REVIEW):
            v.append(Violation("TIER_HALTED", f"{tier.name.value} status is {tier.status.value}"))
        if tier.name == TierName.LOW:
            cfg = self.limits.tiers.LOW
            if tier.status == TierStatus.DERISK or _ge(tier.drawdown, cfg.max_drawdown_derisk):
                if self._low_kind(t.symbol) == "equity":
                    v.append(Violation("LOW_DERISK", f"LOW drawdown {tier.drawdown:.1%}; no equity buys"))
        if tier.name == TierName.MEDIUM and _ge(tier.drawdown, self.limits.tiers.MEDIUM.drawdown_halt):
            v.append(Violation("DRAWDOWN_HALT", f"MEDIUM drawdown {tier.drawdown:.1%} >= 20%"))
        if tier.name == TierName.HIGH:
            cfg = self.limits.tiers.HIGH
            if _ge(tier.drawdown, cfg.drawdown_kill):
                v.append(Violation("DRAWDOWN_KILL", f"HIGH drawdown {tier.drawdown:.1%} >= 35%"))
            if _ge(tier.daily_loss, cfg.daily_loss_limit):
                v.append(Violation("DAILY_LOSS_LIMIT", f"HIGH down {tier.daily_loss:.1%} today"))
            if tier.killed_at and now - tier.killed_at < timedelta(days=cfg.kill_cooloff_days):
                v.append(Violation("KILL_COOLOFF", "HIGH tier is in its post-kill cool-off"))

    def _check_rollout(self, t: Ticket, tier: TierState, state: PortfolioState, v):
        phase = state.rollout_phase
        if phase <= 1:
            v.append(Violation("ROLLOUT_PHASE", "Phase 1: data and dashboards only, no trading"))
            return
        if tier.is_live:
            if self.limits.mode != "live":
                v.append(Violation("ROLLOUT_PHASE", "tier marked live but config mode is paper"))
            if phase == 2:
                v.append(Violation("ROLLOUT_PHASE", "Phase 2 is paper only"))
            if phase == 3 and tier.name == TierName.HIGH:
                v.append(Violation("ROLLOUT_PHASE", "HIGH is not live until Phase 4"))
        if t.instrument == "future":
            cfg = self.limits.tiers.HIGH.phase_b
            if (phase < 5 or tier.name != TierName.HIGH or tier.equity < cfg.min_tier_equity
                    or tier.live_months < cfg.min_live_months):
                v.append(Violation("FUTURES_LOCKED",
                         f"futures need Phase 5, HIGH tier >= ${cfg.min_tier_equity:,.0f} "
                         f"and {cfg.min_live_months} live months"))

    def _low_kind(self, symbol: str) -> str | None:
        s = self.limits.tiers.LOW.sleeves.get(symbol)
        return s.kind if s else None

    def _check_instrument(self, t: Ticket, tier: TierState, state: PortfolioState, v):
        cfg = self.limits.tier(t.tier)
        if t.side == "sell_short":
            v.append(Violation("NO_SHORTING", "short sales are not allowed; use 1x inverse ETFs in MEDIUM"))
        if t.instrument == "leveraged_etf" or t.leverage > 1.0 + 1e-9:
            v.append(Violation("NO_LEVERAGE", f"leverage {t.leverage}x is not allowed"))
        if t.instrument == "inverse_etf":
            if not cfg.allow_inverse_etf:
                v.append(Violation("INSTRUMENT_NOT_ALLOWED", f"inverse ETFs not allowed in {t.tier.value}"))
            elif t.tier == TierName.MEDIUM and cfg.inverse_only_in_regime == "hostile" and state.regime != "hostile":
                v.append(Violation("INVERSE_REGIME", "inverse ETFs only in a hostile regime"))
        if t.tier == TierName.LOW:
            if t.instrument != "etf" or t.symbol not in self.limits.tiers.LOW.sleeves:
                v.append(Violation("INSTRUMENT_NOT_ALLOWED", f"{t.symbol} is not a LOW sleeve ETF"))
        elif t.instrument not in cfg.allowed_instruments and not (t.setup == "TAIL_HEDGE"):
            if t.instrument != "future":
                v.append(Violation("INSTRUMENT_NOT_ALLOWED", f"{t.instrument} not allowed in {t.tier.value}"))
        if t.side == "sell" and t.action in ("open", "add"):
            v.append(Violation("NO_SHORTING", "opening sell is a short"))

        # options
        if t.instrument in ("long_option", "debit_spread", "credit_spread", "naked_option") or t.option:
            self._check_option(t, cfg, v)
        if (t.tier == TierName.HIGH and state.regime == "hostile"
                and self.limits.regime.hostile_blocks_high_longs and self._is_bullish(t)):
            v.append(Violation("HOSTILE_REGIME", "no new HIGH-tier long entries in a hostile regime"))

    def _is_bullish(self, t: Ticket) -> bool:
        if t.option is not None:
            return t.option.structure in BULLISH_OPTION
        return t.side == "buy" and t.instrument != "inverse_etf"

    def _check_option(self, t: Ticket, cfg, v):
        o = t.option
        if o is None:
            v.append(Violation("OPTION_SPEC_MISSING", "option ticket without option details"))
            return
        if t.setup == "TAIL_HEDGE":
            if o.structure != "put_debit_spread" or t.symbol != self.limits.portfolio.tail_hedge.instrument:
                v.append(Violation("OPTION_NOT_ALLOWED", "tail hedge must be an XSP put debit spread"))
            return
        if not cfg.allow_options:
            v.append(Violation("OPTION_NOT_ALLOWED", f"options not allowed in {t.tier.value}"))
            return
        if not o.defined_risk or o.structure not in cfg.allowed_option_structures:
            v.append(Violation("OPTION_NOT_ALLOWED", f"{o.structure} is not an allowed defined-risk structure"))
        if o.max_loss_per_contract > o.debit_per_contract + 1e-9:
            v.append(Violation("OPTION_NOT_ALLOWED", "max loss exceeds debit paid: not defined risk"))
        r = cfg.options
        if not (r.min_dte <= o.dte <= r.max_dte):
            v.append(Violation("OPTION_DTE", f"DTE {o.dte} outside {r.min_dte}-{r.max_dte}"))
        if o.open_interest < r.min_open_interest:
            v.append(Violation("OPTION_LIQUIDITY", f"open interest {o.open_interest} < {r.min_open_interest}"))
        mid = (o.bid + o.ask) / 2
        if mid <= 0 or (o.ask - o.bid) / mid > r.max_spread_pct_of_mid:
            v.append(Violation("OPTION_LIQUIDITY", "bid/ask spread too wide"))
        if o.structure in ("long_call", "long_put"):
            d = abs(o.net_delta)
            if not (r.long_delta_min <= d <= r.long_delta_max):
                v.append(Violation("OPTION_DELTA", f"|delta| {d:.2f} outside {r.long_delta_min}-{r.long_delta_max}"))

    def _check_sizing(self, t: Ticket, tier: TierState, state: PortfolioState, v, notes):
        if t.tier == TierName.LOW:
            return  # LOW is sized by sleeve weights in _check_concentration
        if t.setup == "TAIL_HEDGE":
            self._check_tail_hedge(t, state, v)
            return
        if t.option is None:
            if t.stop is None or t.stop <= 0:
                v.append(Violation("BAD_STOP", "a stop is required"))
                return
            if t.side == "buy" and t.stop >= t.entry:
                v.append(Violation("BAD_STOP", "stop must be below entry for a long"))
                return
        risk_pct, n = sizing.allowed_risk_pct(self.limits, tier, state)
        notes.extend(n)
        budget = tier.equity * risk_pct
        loss = t.max_loss()
        if loss > budget + 0.01:
            v.append(Violation("RISK_PER_TRADE",
                     f"max loss ${loss:,.2f} > allowed ${budget:,.2f} ({risk_pct:.2%} of ${tier.equity:,.2f})"))
        open_risk = sum(p.open_risk for p in tier.positions if not p.is_hedge) + loss
        cap = self.limits.tier(t.tier).max_open_risk
        if open_risk > tier.equity * cap + 0.01:
            v.append(Violation("MAX_OPEN_RISK", f"open risk ${open_risk:,.2f} > {cap:.0%} of tier"))

    def _check_tail_hedge(self, t: Ticket, state: PortfolioState, v):
        th = self.limits.portfolio.tail_hedge
        if t.tier != th.funded_by:
            v.append(Violation("TAIL_HEDGE_BUDGET", f"tail hedge must be funded by {th.funded_by.value}"))
        if t.cost() > state.total_equity * th.annual_budget / 4 + 0.01:
            # Quarterly slice; the annual ledger check lives in the hedge scheduler.
            v.append(Violation("TAIL_HEDGE_BUDGET", "hedge cost exceeds the quarterly budget"))

    def _check_averaging_down(self, t: Ticket, tier: TierState, v):
        pos = tier.position(t.symbol)
        if pos is None or t.action != "add":
            return
        if t.tier == TierName.LOW:
            return  # LOW adds via scheduled rebalances, not discretionary averaging
        if pos.market_price < pos.avg_price:
            v.append(Violation("AVERAGING_DOWN", f"{t.symbol} is below average cost; no adding to losers"))
        if pos.stop is not None and pos.market_price <= pos.stop:
            v.append(Violation("AVERAGING_DOWN", f"{t.symbol} is at/below its stop"))

    def _check_martingale(self, t: Ticket, tier: TierState, v):
        last = tier.last_closed_trade
        if last is None or last.pnl >= 0 or t.tier == TierName.LOW or tier.equity <= 0:
            return
        this_risk = t.max_loss() / tier.equity
        if this_risk > last.risk_pct * 1.0001:
            v.append(Violation("SIZE_UP_AFTER_LOSS",
                     f"risk {this_risk:.2%} exceeds the losing trade's {last.risk_pct:.2%}"))

    def _check_stop_modification(self, t: Ticket, tier: TierState, v):
        pos = tier.position(t.symbol)
        if pos is None or pos.stop is None or t.new_stop is None:
            v.append(Violation("BAD_STOP", "stop modification needs an existing position, stop and new stop"))
            return
        if t.new_stop < pos.stop:
            v.append(Violation("WIDENED_STOP", f"new stop {t.new_stop} is below current {pos.stop}"))
        if t.new_stop >= pos.market_price:
            v.append(Violation("BAD_STOP", "new stop is at/above market; use a close ticket"))

    def _check_concentration(self, t: Ticket, tier: TierState, state: PortfolioState, v):
        existing = tier.position(t.symbol)
        new_value = (existing.value if existing else 0.0) + t.cost()
        if t.tier == TierName.LOW:
            cfg = self.limits.tiers.LOW
            sleeve = cfg.sleeves.get(t.symbol)
            if sleeve is None:
                return
            if tier.cash - t.cost() < tier.equity * cfg.min_cash and sleeve.kind != "cash":
                cash_eq = sum(p.value for p in tier.positions if p.symbol in cfg.cash_equivalents)
                if tier.cash + cash_eq - t.cost() < tier.equity * cfg.min_cash:
                    v.append(Violation("MIN_CASH", "LOW cash + T-bills would fall below 5%"))
            # The cash sleeve absorbs weight freed by the trend filter, so it has no cap.
            cap = sleeve.weight * (1 + cfg.sleeve_rebalance_relative_band)
            if sleeve.kind != "cash" and new_value > tier.equity * cap + 0.01:
                v.append(Violation("MAX_POSITION", f"{t.symbol} would exceed its sleeve band ({cap:.1%})"))
            return

        cfg = self.limits.tier(t.tier)
        pct = sizing.max_position_pct(self.limits, tier, state)
        if t.setup != "TAIL_HEDGE" and new_value > tier.equity * pct + 0.01:
            v.append(Violation("MAX_POSITION", f"{t.symbol} would be {new_value / tier.equity:.1%} of tier > {pct:.0%}"))
        if existing is None and t.setup != "TAIL_HEDGE":
            n_open = sum(1 for p in tier.positions if not p.is_hedge)
            if n_open + 1 > cfg.max_positions:
                v.append(Violation("MAX_POSITIONS", f"would be {n_open + 1} positions > {cfg.max_positions}"))
        if cfg.allowed_instruments and getattr(cfg, "max_sector_pct", None) is not None:
            if t.sector is None and t.instrument == "stock":
                v.append(Violation("INCOMPLETE_TICKET", "sector is required for stocks"))
            elif t.sector:
                sec = sum(p.value for p in tier.positions if p.sector == t.sector) + t.cost()
                if sec > tier.equity * cfg.max_sector_pct + 0.01:
                    v.append(Violation("SECTOR_CAP", f"{t.sector} would be {sec / tier.equity:.1%} > {cfg.max_sector_pct:.0%}"))
        if t.tier == TierName.MEDIUM and t.cost() > tier.cash + 0.01:
            v.append(Violation("INSUFFICIENT_CASH", "not enough cash (no margin)"))
        if t.tier == TierName.HIGH and t.cost() > tier.cash + 0.01:
            v.append(Violation("INSUFFICIENT_CASH", "not enough cash (no margin)"))

    # ---- themes
    def _norm_themes(self, tags) -> set[str]:
        ai = set(self.limits.portfolio.ai_theme_tags)
        return {("ai" if tag in ai else tag) for tag in tags}

    def theme_exposure(self, state: PortfolioState) -> dict[str, float]:
        """Dollar exposure per theme across all tiers, with index look-through."""
        mode = self.limits.portfolio.theme_lookthrough
        lt_factor = 0.5 if mode == "half" else 1.0
        out: dict[str, float] = {}
        for name, tier in state.tiers.items():
            for p in tier.positions:
                if p.is_hedge:
                    continue
                for th in self._norm_themes(p.themes):
                    out[th] = out.get(th, 0.0) + p.value
                if mode == "exclude_low" and name == TierName.LOW:
                    continue
                lt: dict[str, float] = {}
                for th, frac in p.lookthrough.items():
                    k = "ai" if th in self.limits.portfolio.ai_theme_tags else th
                    lt[k] = lt.get(k, 0.0) + frac
                for th, frac in lt.items():
                    if th in self._norm_themes(p.themes):
                        continue  # already counted in full
                    out[th] = out.get(th, 0.0) + p.value * min(frac, 1.0) * lt_factor
        return out

    def _check_themes(self, t: Ticket, state: PortfolioState, v):
        total = state.total_equity
        if total <= 0:
            v.append(Violation("STATE_MISSING", "total equity is zero"))
            return
        exp = self.theme_exposure(state)
        cap = self.limits.portfolio.theme_cap
        add = t.notional() if t.option is not None else t.cost()
        for th in self._norm_themes(t.themes):
            if th in ("cash", "hedge"):
                continue
            after = exp.get(th, 0.0) + add
            if after > total * cap + 0.01:
                v.append(Violation("THEME_CAP", f"theme '{th}' would be {after / total:.1%} of portfolio > {cap:.0%}"))
        # open-risk per theme
        cap_r = self.limits.portfolio.max_theme_open_risk
        for th in self._norm_themes(t.themes):
            if th in ("cash", "hedge"):
                continue
            risk = t.max_loss() if t.tier != TierName.LOW else 0.0
            for tier in state.tiers.values():
                if tier.name == TierName.LOW:
                    continue
                for p in tier.positions:
                    if not p.is_hedge and th in self._norm_themes(p.themes):
                        risk += p.open_risk
            if risk > total * cap_r + 0.01:
                v.append(Violation("THEME_RISK_CAP", f"open risk on '{th}' ${risk:,.2f} > {cap_r:.0%} of portfolio"))

    # ---- calendar
    def _check_calendar(self, t: Ticket, state: PortfolioState, now: datetime, v):
        b = self.limits.blackouts
        window = timedelta(hours=b.hours_before_report)
        tags = set(t.themes)
        for gap in state.calendar_gaps:
            if gap in b.global_events or (gap in b.tagged_events and tags & set(b.tagged_events[gap])):
                v.append(Violation("CALENDAR_UNKNOWN", f"upcoming {gap} dates unknown; can't check blackout"))
        for ev in state.events:
            if not (now <= ev.at <= now + window):
                continue
            if t.thesis_event == ev.name:
                continue
            if ev.name in b.global_events:
                v.append(Violation("EVENT_BLACKOUT", f"{ev.name} within {b.hours_before_report:.0f}h"))
            elif ev.name in b.tagged_events and tags & set(b.tagged_events[ev.name]):
                v.append(Violation("EVENT_BLACKOUT", f"{ev.name} within {b.hours_before_report:.0f}h for tagged ticket"))
        if t.earnings_date is not None and t.thesis_event != "EARNINGS":
            if t.earnings_date >= now.date():
                days = _trading_days_between(now, t.earnings_date)
                if days <= b.earnings_blackout_trading_days:
                    v.append(Violation("EARNINGS_BLACKOUT", f"earnings in {days} trading days"))
        elif t.instrument == "stock" and t.earnings_date is None and t.thesis_event != "EARNINGS":
            v.append(Violation("INCOMPLETE_TICKET", "earnings_date is required for stock tickets"))
