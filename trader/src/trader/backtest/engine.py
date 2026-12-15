"""Daily event-driven backtester for all three tiers.

Fidelity rules:
- Signals are computed on the close of day t; every order fills on day t+1
  (at the open, or at a trigger/stop level inside day t+1's range). No lookahead.
- Every entry, LOW trades included, goes through the same RiskEngine as live
  trading. Rejections are counted by rule code.
- Contributions ($1,000 on each month's first trading day) are routed by the
  same allocate_contribution() used live, and recorded in unit-value ledgers,
  so deposits never inflate returns.
- No margin: a fill is cut to what cash can pay for.
- Taxable sales use highest-cost lots first (Q17); realized gains are split
  into short- and long-term.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from trader import indicators as ind
from trader.allocation import allocate_contribution
from trader.config import Limits, TierName
from trader.low import (Holding as LowHolding, LowState, contribution_plan, plan_to_tickets,
                        run_daily)
from trader.models import (PortfolioState, Position, Quote, RedTeamReport, ScheduledEvent, Ticket,
                           TierState, TierStatus)
from trader.nav import NavBook, TOTAL
from trader.regime import regime_frame
from trader.risk.engine import RiskEngine
from trader.scanners.common import Candidate, SymbolInfo, Universe
from trader.scanners.high import ThemeFlag, scan_high
from trader.scanners.medium import scan_medium

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BT = ROOT / "config" / "backtest.yaml"
LOOKBACK = 300                       # rows of history handed to scanners each day


# ------------------------------------------------------------------ config
class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Costs(_S):
    slippage_bps: dict[str, float]
    commission_per_trade: dict[str, float]
    regulatory_fee_bps_on_sells: float


class Exec(_S):
    max_gap_from_ticket: float
    m1_max_chase: float


class Contrib(_S):
    day: str


class AfterHalt(_S):
    auto_resume: bool


class BTConfig(_S):
    start: str
    end: str | None
    costs: Costs
    execution: Exec
    contributions: Contrib
    after_halt: AfterHalt
    not_modeled: list[str]
    proxies: dict[str, list[str]] = {}
    cash_earns_tbill: bool = True
    cash_yield_haircut_bps: float = 15.0


def load_bt_config(path=DEFAULT_BT) -> BTConfig:
    return BTConfig.model_validate(yaml.safe_load(Path(path).read_text()))


# ------------------------------------------------------------------ book-keeping
@dataclass
class Lot:
    qty: float
    cost: float          # per share, including buy costs
    opened: date


@dataclass
class Holding:
    symbol: str
    kind: str
    lots: list[Lot] = field(default_factory=list)
    # trade management (MEDIUM / HIGH)
    setup: str = ""
    stop: float | None = None
    target: float | None = None
    trail_atr: float | None = None
    time_limit: int | None = None
    entry_date: date | None = None
    initial_risk: float = 0.0
    half_taken: bool = False
    days_held: int = 0
    themes: tuple[str, ...] = ()
    sector: str | None = None
    pnl: float = 0.0               # realized so far on this trade

    @property
    def qty(self) -> float:
        return sum(l.qty for l in self.lots)

    @property
    def avg_cost(self) -> float:
        q = self.qty
        return sum(l.qty * l.cost for l in self.lots) / q if q else 0.0


@dataclass
class Account:
    tier: TierName
    cash: float = 0.0
    holdings: dict[str, Holding] = field(default_factory=dict)
    status: TierStatus = TierStatus.ACTIVE
    killed_at: date | None = None
    daily_loss_breached_prev_day: bool = False

    def equity(self, px: dict[str, float]) -> float:
        return self.cash + sum(h.qty * px[s] for s, h in self.holdings.items())


@dataclass
class Fill:
    date: date
    tier: str
    symbol: str
    side: str
    qty: float
    price: float
    costs: float
    reason: str


@dataclass
class ClosedTrade:
    tier: str
    setup: str
    symbol: str
    entry_date: date
    exit_date: date
    pnl: float
    r_multiple: float
    days: int


@dataclass
class Realized:
    date: date
    tier: str
    symbol: str
    gain: float
    term: str            # short | long


@dataclass
class PendingOrder:
    tier: TierName
    symbol: str
    side: str
    qty: float
    kind: str            # open | buy_stop
    ref_price: float
    reason: str
    trigger: float | None = None
    candidate: Candidate | None = None


@dataclass
class Result:
    dates: list[date]
    equity: dict[str, list[float]]
    unit_value: dict[str, list[float]]
    contributions: dict[str, float]
    fills: list[Fill]
    trades: list[ClosedTrade]
    realized: list[Realized]
    rejections: dict[str, int]
    regime_counts: dict[str, int]
    events: list[str]
    costs_paid: float
    not_modeled: list[str]
    interest: float = 0.0


# ------------------------------------------------------------------ engine
class Backtester:
    def __init__(self, limits: Limits, uni: Universe, cfg: BTConfig,
                 prices: dict[str, pd.DataFrame], infos: Callable[[str, date], SymbolInfo | None],
                 vix: pd.Series, vix3m: pd.Series, credit: pd.Series | None = None,
                 cot: dict[str, pd.DataFrame] | None = None, inventories: dict[str, pd.Series] | None = None,
                 theme_flags: Callable[[date], dict[str, ThemeFlag]] | None = None,
                 events: list[ScheduledEvent] | None = None, tbill_yield: pd.Series | None = None):
        self.limits, self.uni, self.cfg = limits, uni, cfg
        self.prices = {s: df.sort_index() for s, df in prices.items()}
        self.infos = infos
        self.engine = RiskEngine(limits)
        r = limits.regime
        if credit is None:
            if r.credit_source != "hyg_ief":
                raise ValueError("credit series required for hy_oas")
            credit = (self.prices["HYG"]["close_adj"] / self.prices["IEF"]["close_adj"]).dropna()
        self.regimes = regime_frame(limits, self.prices[r.index_symbol]["close_adj"], vix, vix3m, credit)
        self.cot, self.inv = cot or {}, inventories or {}
        self.theme_flags = theme_flags or (lambda d: {})
        self.events = sorted(events or [], key=lambda e: e.at)
        self.tbill = tbill_yield.dropna().sort_index() if (tbill_yield is not None and cfg.cash_earns_tbill) else None
        self.interest = 0.0

        self.accounts = {t: Account(t) for t in TierName}
        self.book = NavBook()
        self.low_state = LowState()
        self.pending: list[PendingOrder] = []
        self.fills: list[Fill] = []
        self.trades: list[ClosedTrade] = []
        self.realized: list[Realized] = []
        self.rejections: dict[str, int] = {}
        self.log: list[str] = []
        self.costs_paid = 0.0
        self._ticket_n = 0

    # -------------------------------------------------------------- helpers
    def _bar(self, sym: str, d: date) -> pd.Series | None:
        df = self.prices.get(sym)
        ts = pd.Timestamp(d)
        return df.loc[ts] if df is not None and ts in df.index else None

    def _close(self, sym: str, d: date) -> float:
        df = self.prices[sym]
        s = df["close"][df.index <= pd.Timestamp(d)]
        return float(s.iloc[-1])

    def _px(self, d: date) -> dict[str, float]:
        return {s: self._close(s, d) for a in self.accounts.values() for s in a.holdings}

    def _kind(self, sym: str, d: date) -> str:
        if sym in self.limits.tiers.LOW.sleeves:
            return "etf"
        info = self.infos(sym, d)
        return info.kind if info else "stock"

    def _slip(self, kind: str) -> float:
        return self.cfg.costs.slippage_bps.get(kind, 10.0) / 1e4

    def _buy(self, acct: Account, sym: str, qty: float, price: float, d: date, reason: str, kind: str) -> float:
        fill = price * (1 + self._slip(kind))
        comm = self.cfg.costs.commission_per_trade.get(kind, 0.0)
        qty = min(qty, math.floor((acct.cash - comm) / fill)) if fill > 0 else 0
        if qty <= 0:
            return 0
        acct.cash -= qty * fill + comm
        h = acct.holdings.setdefault(sym, Holding(sym, kind))
        h.lots.append(Lot(qty, fill + comm / qty, d))
        self.costs_paid += qty * (fill - price) + comm
        self.fills.append(Fill(d, acct.tier.value, sym, "buy", qty, fill, qty * (fill - price) + comm, reason))
        return qty

    def _sell(self, acct: Account, sym: str, qty: float, price: float, d: date, reason: str) -> float:
        h = acct.holdings.get(sym)
        if h is None or qty <= 0:
            return 0
        qty = min(qty, h.qty)
        fill = price * (1 - self._slip(h.kind))
        fees = qty * fill * self.cfg.costs.regulatory_fee_bps_on_sells / 1e4 + \
            self.cfg.costs.commission_per_trade.get(h.kind, 0.0)
        proceeds = qty * fill - fees
        acct.cash += proceeds
        left, basis = qty, 0.0
        for lot in sorted(h.lots, key=lambda l: -l.cost):        # highest cost first (Q17)
            if left <= 0:
                break
            take = min(lot.qty, left)
            gain = take * (fill - lot.cost) - fees * take / qty
            term = "long" if (d - lot.opened).days > 365 else "short"
            self.realized.append(Realized(d, acct.tier.value, sym, gain, term))
            basis += take * lot.cost
            lot.qty -= take
            left -= take
        h.lots = [l for l in h.lots if l.qty > 1e-9]
        h.pnl += proceeds - basis
        self.costs_paid += qty * (price - fill) + fees
        self.fills.append(Fill(d, acct.tier.value, sym, "sell", qty, fill, qty * (price - fill) + fees, reason))
        if h.qty <= 1e-9:
            if h.setup:
                r = h.pnl / h.initial_risk if h.initial_risk > 0 else 0.0
                self.trades.append(ClosedTrade(acct.tier.value, h.setup, sym, h.entry_date, d, h.pnl, r,
                                               h.days_held))
            del acct.holdings[sym]
        return qty

    def _tier_state(self, t: TierName, d: date, px: dict[str, float]) -> TierState:
        a, led = self.accounts[t], self.book[t]
        positions = []
        for s, h in a.holdings.items():
            p = px.get(s, h.avg_cost)
            positions.append(Position(symbol=s, instrument=h.kind if h.kind in ("stock", "etf", "inverse_etf") else "stock",
                                      quantity=h.qty, avg_price=h.avg_cost, market_price=p, stop=h.stop,
                                      sector=h.sector, themes=list(h.themes)))
        return TierState(name=t, equity=a.equity(px), cash=a.cash, unit_value=led.unit_value,
                         peak_unit_value=led.peak_unit_value, prior_close_unit_value=led.prior_close_unit_value,
                         status=a.status,
                         killed_at=datetime.combine(a.killed_at, time(16), ET) if a.killed_at else None,
                         daily_loss_breached_prev_day=a.daily_loss_breached_prev_day, positions=positions)

    def _portfolio_state(self, d: date, regime: str) -> PortfolioState:
        px = self._px(d)
        now = datetime.combine(d, time(16, 30), ET)
        ev = [e for e in self.events if now <= e.at <= now + timedelta(days=2)]
        return PortfolioState(tiers={t: self._tier_state(t, d, px) for t in TierName},
                              regime=regime if regime != "unknown" else "hostile",
                              events=ev, rollout_phase=2)

    def _quote(self, sym: str, price: float, d: date) -> Quote:
        now = datetime.combine(d, time(16, 30), ET)
        return Quote(symbol=sym, bid=price * 0.9999, ask=price * 1.0001, last=price, timestamp=now)

    def _check(self, ticket: Ticket, state: PortfolioState, d: date) -> bool:
        dec = self.engine.check(ticket, state, self._quote(ticket.symbol, ticket.reference_price, d),
                                datetime.combine(d, time(16, 30), ET))
        for code in dec.codes:
            self.rejections[code] = self.rejections.get(code, 0) + 1
        return dec.approved

    # -------------------------------------------------------------- daily steps
    def _deposit(self, d: date, equities_before: dict[str, float]) -> dict[TierName, float]:
        a = self.accounts
        if not self.book[TOTAL].units:                     # first day: starting capital
            amt = self.limits.capital.starting_capital
            split = {t: amt * self.limits.allocation.targets[t] for t in TierName}
        else:
            states = {t: TierState(name=t, equity=equities_before[t.value], cash=a[t].cash,
                                   unit_value=self.book[t].unit_value,
                                   peak_unit_value=self.book[t].peak_unit_value,
                                   prior_close_unit_value=self.book[t].prior_close_unit_value,
                                   status=a[t].status) for t in TierName}
            if self.low_state.derisk:
                states[TierName.LOW] = states[TierName.LOW].model_copy(update={"status": TierStatus.DERISK})
            split = allocate_contribution(self.limits, states, self.limits.capital.monthly_contribution).amounts
        ts = datetime.combine(d, time(9, 0), ET)
        running = dict(equities_before)
        for t, amt in split.items():
            if amt > 0:
                self.book.deposit(t, amt, running, ts)
                a[t].cash += amt
                running[t.value] += amt
        return split

    def _execute_pending(self, d: date):
        todo, self.pending = self.pending, []
        for o in sorted(todo, key=lambda o: o.side != "sell"):        # sells first: they fund buys
            acct = self.accounts[o.tier]
            bar = self._bar(o.symbol, d)
            if bar is None:
                self.pending.append(o)                                 # no bar today (holiday/halt)
                continue
            op = float(bar["open"])
            if o.side == "sell":
                self._sell(acct, o.symbol, o.qty, op, d, o.reason)
                continue
            if o.candidate is None:
                # LOW rule trade: live, an expired ticket is regenerated at the next approval
                # window, so the backtest fills it at the open rather than dropping it.
                self._buy(acct, o.symbol, o.qty, op, d, o.reason, "etf")
                continue
            c = o.candidate
            if o.kind == "buy_stop":
                if float(bar["high"]) <= o.trigger:
                    continue                                          # never triggered: ticket lapses
                fill = max(op, o.trigger)
                if fill > o.trigger * (1 + self.cfg.execution.m1_max_chase):
                    continue
            else:
                fill = op
                if abs(op / o.ref_price - 1) > self.cfg.execution.max_gap_from_ticket:
                    self.rejections["EXPIRED_GAP"] = self.rejections.get("EXPIRED_GAP", 0) + 1
                    continue
            if c.stop is not None and fill <= c.stop:
                continue
            got = self._buy(acct, o.symbol, o.qty, fill, d, o.reason, c.instrument if c.instrument != "stock" else "stock")
            if got:
                h = acct.holdings[o.symbol]
                rules = self.limits.tier(o.tier).setups[c.setup]
                h.setup, h.stop, h.target = c.setup, c.stop, c.target
                h.trail_atr, h.time_limit = rules.trail_atr, c.time_limit_days
                h.entry_date, h.days_held = d, 0
                h.initial_risk = (h.avg_cost - c.stop) * got if c.stop else 0.0
                h.themes, h.sector = tuple(c.themes), c.sector

    def _manage_intraday(self, d: date):
        for t in (TierName.MEDIUM, TierName.HIGH):
            acct = self.accounts[t]
            for sym, h in list(acct.holdings.items()):
                bar = self._bar(sym, d)
                if bar is None or h.stop is None:
                    continue
                op, hi, lo = float(bar["open"]), float(bar["high"]), float(bar["low"])
                if op <= h.stop:
                    self._sell(acct, sym, h.qty, op, d, "stop (gap)")
                elif lo <= h.stop:
                    self._sell(acct, sym, h.qty, h.stop, d, "stop")
                elif h.target and not h.half_taken and hi >= h.target:
                    half = math.floor(h.qty / 2)
                    if half > 0:
                        self._sell(acct, sym, half, max(op, h.target), d, "target: half")
                    h.half_taken = True

    def _accrue_cash(self, d: date, days: int):
        """Idle cash earns the latest known T-bill yield (no lookahead) minus the haircut."""
        if self.tbill is None:
            return
        y = self.tbill[self.tbill.index <= pd.Timestamp(d)]
        if not len(y):
            return
        rate = max(0.0, float(y.iloc[-1]) / 100 - self.cfg.cash_yield_haircut_bps / 1e4)
        f = (1 + rate) ** (days / 365) - 1
        for a in self.accounts.values():
            if a.cash > 0:
                self.interest += a.cash * f
                a.cash += a.cash * f

    def _after_close(self, d: date, regime: str, month_end: bool, quarter_end: bool, low_cash_new: bool):
        lim = self.limits
        px = self._px(d)
        eq = {t.value: self.accounts[t].equity(px) for t in TierName}
        self.book.mark(eq, datetime.combine(d, time(16), ET))
        med, high = self.accounts[TierName.MEDIUM], self.accounts[TierName.HIGH]

        # ---- tier halts / kills
        if med.status == TierStatus.ACTIVE and self.book["MEDIUM"].drawdown >= lim.tiers.MEDIUM.drawdown_halt - 1e-9:
            med.status = TierStatus.HALTED
            self.log.append(f"{d}: MEDIUM drawdown {self.book['MEDIUM'].drawdown:.1%}: halted, review required")
        if high.status == TierStatus.ACTIVE and self.book["HIGH"].drawdown >= lim.tiers.HIGH.drawdown_kill - 1e-9:
            high.status, high.killed_at = TierStatus.KILLED, d
            self.log.append(f"{d}: HIGH drawdown {self.book['HIGH'].drawdown:.1%}: KILL, flatten")
            for s, h in high.holdings.items():
                self.pending.append(PendingOrder(TierName.HIGH, s, "sell", h.qty, "open", px[s], "kill switch"))
        high.daily_loss_breached_prev_day = self.book["HIGH"].daily_loss >= lim.tiers.HIGH.daily_loss_limit - 1e-9

        # ---- trade management after the close: time limits and trailing stops
        for t in (TierName.MEDIUM, TierName.HIGH):
            for s, h in self.accounts[t].holdings.items():
                h.days_held += 1
                if h.time_limit and h.days_held >= h.time_limit:
                    self.pending.append(PendingOrder(t, s, "sell", h.qty, "open", px[s], "time limit"))
                elif h.half_taken and h.trail_atr:
                    df = self.prices[s][self.prices[s].index <= pd.Timestamp(d)].iloc[-60:]
                    if len(df) >= 25:
                        h.stop = max(h.stop or 0.0, ind.chandelier_stop(df, h.trail_atr))   # never lower

        # ---- LOW rules
        self._run_low(d, month_end, quarter_end, low_cash_new)

        # ---- MEDIUM / HIGH entries
        if regime != "unknown":
            self._run_scanners(d, regime)

        for led in self.book.ledgers.values():                         # today's close = tomorrow's reference
            led.prior_close_unit_value = led.unit_value

    def _run_low(self, d: date, month_end: bool, quarter_end: bool, low_cash_new: bool):
        lim, acct = self.limits, self.accounts[TierName.LOW]
        cut = pd.Timestamp(d)
        closes = {s: self.prices[s]["close"][self.prices[s].index <= cut] for s in lim.tiers.LOW.sleeves}
        px = {s: float(c.iloc[-1]) for s, c in closes.items()}
        hold = {s: LowHolding(h.qty, px[s], h.avg_cost) for s, h in acct.holdings.items()}
        dec = run_daily(lim, d, self.low_state, closes, hold, acct.cash, self.book["LOW"].drawdown,
                        month_end, quarter_end)
        self.low_state = dec.state
        self.log += [f"{d}: LOW {a}" for a in dec.alerts]
        plans = dec.plans
        if not plans and (low_cash_new or acct.cash > 0.02 * self.book["LOW"].equity):
            plans = [contribution_plan(lim, self.low_state, hold, px, acct.cash)]
        state = self._portfolio_state(d, "benign")
        for p in plans:
            for tk in plan_to_tickets(lim, p, hold, datetime.combine(d, time(16, 30), ET)):
                if tk.side == "sell" or self._check(tk, state, d):
                    self.pending.append(PendingOrder(TierName.LOW, tk.symbol, tk.side, tk.quantity, "open",
                                                     tk.entry, f"LOW {p.mode}"))

    def _complete(self, c: Candidate, d: date) -> Ticket:
        """Backtest stand-in for the research + red-team agents: placeholder text only."""
        self._ticket_n += 1
        ref = c.entry if c.option is None else c.option.underlying_price
        t = c.to_draft_ticket(f"BT-{self._ticket_n}", datetime.combine(d, time(16, 30), ET), ref)
        return t.model_copy(update=dict(
            thesis=f"[backtest] {c.setup} mechanical signal", probability=0.5,
            timeframe=d + timedelta(days=max(2, int(c.time_limit_days * 1.5))),
            counterargument="[backtest] not evaluated",
            red_team=RedTeamReport(score=5, summary="[backtest]", priced_in="-", bear_case="-",
                                   historical_analogs="-")))

    def _run_scanners(self, d: date, regime: str):
        cut = pd.Timestamp(d)
        frames = {}
        for s, df in self.prices.items():
            w = df[df.index <= cut].iloc[-LOOKBACK:]
            if len(w) and w.index[-1] == cut:
                frames[s] = w
        infos = {s: i for s in frames if (i := self.infos(s, d)) is not None}
        for tier in (TierName.MEDIUM, TierName.HIGH):
            if self.accounts[tier].status != TierStatus.ACTIVE:
                continue
            state = self._portfolio_state(d, regime)
            if tier == TierName.MEDIUM:
                cands, _ = scan_medium(self.limits, self.uni, state, d, frames, infos, self.cot, self.inv)
            else:
                cands, _ = scan_high(self.limits, self.uni, state, d, frames, infos, self.theme_flags(d))
            pending_syms = {o.symbol for o in self.pending if o.tier == tier}
            for c in cands:
                if c.symbol in pending_syms or c.option is not None:
                    continue
                tk = self._complete(c, d)
                if self._check(tk, state, d):
                    kind = "buy_stop" if c.setup == "M1_trend_pullback" else "open"
                    self.pending.append(PendingOrder(tier, c.symbol, "buy", c.quantity, kind, c.entry,
                                                     c.setup, trigger=c.entry if kind == "buy_stop" else None,
                                                     candidate=c))
                    pending_syms.add(c.symbol)
                    # reserve the slot so later candidates today see it (positions, cash, theme caps)
                    ts = state.tiers[tier]
                    ts.positions.append(Position(symbol=c.symbol, instrument="stock", quantity=c.quantity,
                                                 avg_price=c.entry, market_price=c.entry, stop=c.stop,
                                                 sector=c.sector, themes=c.themes))
                    state.tiers[tier] = ts.model_copy(update={"cash": ts.cash - c.entry * c.quantity})

    # -------------------------------------------------------------- run
    def run(self, start: date | None = None, end: date | None = None) -> Result:
        idx = self.prices[self.limits.regime.index_symbol].index
        start = pd.Timestamp(start or self.cfg.start)
        end = pd.Timestamp(end or self.cfg.end or idx[-1])
        days = [ts.date() for ts in idx if start <= ts <= end]
        if not days:
            raise ValueError("no trading days in range")
        need = self.limits.tiers.LOW.trend_filter.sma_days
        short = [s for s in self.limits.tiers.LOW.sleeves
                 if s not in self.prices or (self.prices[s].index < start).sum() < need]
        if short:
            raise ValueError(f"LOW sleeves need {need} days of history before {start.date()}: {short} "
                             f"(splice proxies with trader.backtest.proxies)")
        eq_hist = {k: [] for k in [t.value for t in TierName] + [TOTAL]}
        uv_hist = {k: [] for k in eq_hist}
        prev_eq = {t.value: 0.0 for t in TierName}
        for i, d in enumerate(days):
            nxt = days[i + 1] if i + 1 < len(days) else None
            month_end = nxt is None or nxt.month != d.month
            quarter_end = month_end and d.month in (3, 6, 9, 12)
            new_month = i == 0 or days[i - 1].month != d.month
            if i:                                             # interest on yesterday's closing cash
                self._accrue_cash(days[i - 1], (d - days[i - 1]).days)
                prev_eq = {t.value: self.accounts[t].equity(self._px(days[i - 1])) for t in TierName}
            split = self._deposit(d, prev_eq) if new_month else {}
            self._execute_pending(d)
            self._manage_intraday(d)
            regime = self.regimes["regime"].get(pd.Timestamp(d), "unknown")
            self._after_close(d, regime, month_end, quarter_end, split.get(TierName.LOW, 0) > 0)
            for k, led in self.book.ledgers.items():
                eq_hist[k].append(led.equity)
                uv_hist[k].append(led.unit_value)
            prev_eq = {t.value: self.book[t].equity for t in TierName}
        counts = self.regimes["regime"].loc[pd.Timestamp(days[0]):pd.Timestamp(days[-1])].value_counts().to_dict()
        return Result(days, eq_hist, uv_hist, {k: l.contributions for k, l in self.book.ledgers.items()},
                      self.fills, self.trades, self.realized, dict(self.rejections), counts, self.log,
                      self.costs_paid, list(self.cfg.not_modeled), self.interest)
