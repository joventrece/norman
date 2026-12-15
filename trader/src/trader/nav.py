"""Unit-value (time-weighted) NAV accounting, per tier and for the total.

Each tier works like a small fund. A deposit buys units at the current unit
value, so deposits change equity but not unit value; only market gains and
losses move it. That way the $1,000 monthly contribution can never hide a
drawdown (decision Q12).

    unit_value = equity / units
    drawdown   = 1 - unit_value / peak_unit_value
    daily loss = 1 - unit_value / prior_close_unit_value

The NavBook can be rebuilt from the journal (DEPOSIT, WITHDRAWAL and NAV_MARK
events), so the journal stays the single source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from trader.config import Limits, TierName
from trader.journal import EventKind, Journal

TOTAL = "TOTAL"


@dataclass
class UnitLedger:
    name: str
    units: float = 0.0
    unit_value: float = 1.0
    peak_unit_value: float = 1.0
    prior_close_unit_value: float = 1.0
    contributions: float = 0.0          # net deposits minus withdrawals
    equity: float = 0.0
    last_mark: datetime | None = None
    history: list[tuple[datetime, float, float]] = field(default_factory=list)  # (ts, equity, unit_value)

    def _reprice(self, equity: float) -> None:
        if equity < 0:
            raise ValueError(f"{self.name}: equity cannot be negative (no margin)")
        if self.units > 0:
            self.unit_value = equity / self.units
        self.equity = equity

    def mark(self, equity: float, ts: datetime, close: bool = False) -> None:
        """Record a market valuation. `close=True` sets the next day's daily-loss reference."""
        if ts.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        self._reprice(equity)
        if self.units > 0:
            self.peak_unit_value = max(self.peak_unit_value, self.unit_value)
            if close:
                self.prior_close_unit_value = self.unit_value
        self.last_mark = ts
        self.history.append((ts, self.equity, self.unit_value))

    def deposit(self, amount: float, equity_before: float, ts: datetime) -> float:
        """Buy units at the pre-deposit unit value. Returns units issued."""
        if amount <= 0:
            raise ValueError("deposit must be positive")
        self.mark(equity_before, ts)
        if self.units > 0 and self.unit_value <= 0:
            raise ValueError(f"{self.name}: unit value is zero; tier was wiped out, review required")
        issued = amount / self.unit_value
        self.units += issued
        self.contributions += amount
        self.equity = equity_before + amount
        self.history.append((ts, self.equity, self.unit_value))
        return issued

    def withdraw(self, amount: float, equity_before: float, ts: datetime) -> float:
        if amount <= 0:
            raise ValueError("withdrawal must be positive")
        if amount > equity_before + 1e-9:
            raise ValueError("cannot withdraw more than equity")
        self.mark(equity_before, ts)
        redeemed = amount / self.unit_value
        self.units -= redeemed
        self.contributions -= amount
        self.equity = equity_before - amount
        self.history.append((ts, self.equity, self.unit_value))
        return redeemed

    @property
    def drawdown(self) -> float:
        return max(0.0, 1.0 - self.unit_value / self.peak_unit_value)

    @property
    def daily_loss(self) -> float:
        return max(0.0, 1.0 - self.unit_value / self.prior_close_unit_value)

    @property
    def market_gain(self) -> float:
        """Contributions vs market gains, for the monthly report."""
        return self.equity - self.contributions

    @property
    def time_weighted_return(self) -> float:
        return self.unit_value - 1.0

    def tier_state_fields(self) -> dict:
        """Fields to build a TierState for the risk engine."""
        return dict(equity=self.equity, unit_value=self.unit_value,
                    peak_unit_value=self.peak_unit_value,
                    prior_close_unit_value=self.prior_close_unit_value)


class NavBook:
    """One UnitLedger per tier plus a TOTAL ledger for the whole portfolio."""

    def __init__(self, journal: Journal | None = None):
        self.journal = journal
        self.ledgers: dict[str, UnitLedger] = {t.value: UnitLedger(t.value) for t in TierName}
        self.ledgers[TOTAL] = UnitLedger(TOTAL)

    def __getitem__(self, tier: TierName | str) -> UnitLedger:
        return self.ledgers[getattr(tier, "value", tier)]

    def _total_equity(self, override: dict[str, float]) -> float:
        return sum(override.get(t.value, self.ledgers[t.value].equity) for t in TierName)

    # Every write goes to the journal first, then to memory, so replay matches.
    def deposit(self, tier: TierName | str, amount: float, equity_before: dict[str, float],
                ts: datetime) -> None:
        """`equity_before` = broker equity of EVERY tier just before the deposit lands."""
        tier = getattr(tier, "value", tier)
        self._check_all_tiers(equity_before)
        if self.journal:
            self.journal.append(EventKind.DEPOSIT, {"amount": amount, "equity_before": equity_before},
                                tier=tier, ts=ts)
        self._apply_deposit(tier, amount, equity_before, ts)

    def withdraw(self, tier: TierName | str, amount: float, equity_before: dict[str, float],
                 ts: datetime) -> None:
        tier = getattr(tier, "value", tier)
        self._check_all_tiers(equity_before)
        if self.journal:
            self.journal.append(EventKind.WITHDRAWAL, {"amount": amount, "equity_before": equity_before},
                                tier=tier, ts=ts)
        self._apply_withdrawal(tier, amount, equity_before, ts)

    def mark(self, equity: dict[str, float], ts: datetime, close: bool = False) -> None:
        self._check_all_tiers(equity)
        if self.journal:
            self.journal.append(EventKind.NAV_MARK, {"equity": equity, "close": close}, ts=ts)
        self._apply_mark(equity, ts, close)

    @staticmethod
    def _check_all_tiers(equity: dict[str, float]) -> None:
        missing = {t.value for t in TierName} - set(equity)
        if missing:
            raise ValueError(f"equity missing for tiers {sorted(missing)}: fail closed")

    def _apply_mark(self, equity, ts, close):
        for t in TierName:
            self.ledgers[t.value].mark(equity[t.value], ts, close)
        self.ledgers[TOTAL].mark(self._total_equity(equity), ts, close)

    def _apply_deposit(self, tier, amount, equity_before, ts):
        for t in TierName:
            if t.value != tier:
                self.ledgers[t.value].mark(equity_before[t.value], ts)
        self.ledgers[tier].deposit(amount, equity_before[tier], ts)
        self.ledgers[TOTAL].deposit(amount, self._total_equity(equity_before), ts)

    def _apply_withdrawal(self, tier, amount, equity_before, ts):
        for t in TierName:
            if t.value != tier:
                self.ledgers[t.value].mark(equity_before[t.value], ts)
        self.ledgers[tier].withdraw(amount, equity_before[tier], ts)
        self.ledgers[TOTAL].withdraw(amount, self._total_equity(equity_before), ts)

    @classmethod
    def replay(cls, journal: Journal) -> "NavBook":
        """Rebuild the book purely from journal events (verifies the chain first)."""
        journal.verify()
        book = cls(journal=None)
        for ev in journal.events():
            p = ev.payload
            if ev.kind == EventKind.DEPOSIT:
                book._apply_deposit(ev.tier, p["amount"], p["equity_before"], ev.ts)
            elif ev.kind == EventKind.WITHDRAWAL:
                book._apply_withdrawal(ev.tier, p["amount"], p["equity_before"], ev.ts)
            elif ev.kind == EventKind.NAV_MARK:
                book._apply_mark(p["equity"], ev.ts, p["close"])
        book.journal = journal
        return book


# ---------------------------------------------------------------- dollar limits
def tier_dollar_limits(limits: Limits, tier: TierName | str, equity: float,
                       rollout_phase: int = 1) -> dict[str, float]:
    """Dollar value of each percentage limit for a tier, recomputed after every deposit."""
    tier = TierName(getattr(tier, "value", tier))
    cfg = limits.tier(tier)
    if tier == TierName.LOW:
        return {"min_cash": equity * cfg.min_cash,
                "derisk_drawdown": equity * cfg.max_drawdown_derisk,
                **{f"sleeve_{s}": equity * sl.weight for s, sl in cfg.sleeves.items()}}
    out = {"risk_per_trade": equity * cfg.risk_per_trade,
           "max_position": equity * cfg.max_position_pct,
           "max_open_risk": equity * cfg.max_open_risk}
    if tier == TierName.MEDIUM:
        if rollout_phase == 3:
            out["risk_per_trade"] = equity * cfg.phase3_half_size.risk_per_trade
            out["max_position"] = equity * cfg.phase3_half_size.max_position_pct
        out["max_sector"] = equity * cfg.max_sector_pct
        out["halt_drawdown"] = equity * cfg.drawdown_halt
    else:
        out["daily_loss_limit"] = equity * cfg.daily_loss_limit
        out["kill_drawdown"] = equity * cfg.drawdown_kill
    return out
