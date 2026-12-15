"""Domain models shared by the risk engine, approvals, execution and journal."""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from trader.config import TierName

Instrument = Literal[
    "stock", "etf", "inverse_etf", "leveraged_etf",
    "long_option", "debit_spread", "credit_spread", "naked_option", "future",
]
OptionStructure = Literal[
    "long_call", "long_put", "call_debit_spread", "put_debit_spread",
    "naked_call", "naked_put", "credit_spread",
]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- tickets
class RedTeamReport(Model):
    score: float = Field(ge=0, le=10)          # 0 = kill it, 10 = no objections
    summary: str
    priced_in: str
    bear_case: str
    historical_analogs: str


class OptionSpec(Model):
    structure: OptionStructure
    expiry: date
    dte: int
    contracts: int = Field(gt=0)
    debit_per_contract: float = Field(ge=0)    # dollars per 1-lot (already x100)
    max_loss_per_contract: float = Field(ge=0) # for defined-risk structures == debit
    net_delta: float                           # per contract, in underlying-share units /100
    underlying_price: float = Field(gt=0)
    open_interest: int = Field(ge=0)
    bid: float = Field(ge=0)
    ask: float = Field(ge=0)
    defined_risk: bool


class Ticket(Model):
    id: str
    tier: TierName
    setup: str
    symbol: str
    instrument: Instrument
    action: Literal["open", "add", "reduce", "close", "modify_stop"]
    side: Literal["buy", "sell", "sell_short"]
    order_type: Literal["limit", "market"] = "limit"
    quantity: float = Field(ge=0)
    entry: float = Field(ge=0)
    stop: float | None = None
    new_stop: float | None = None              # for modify_stop
    target: float | None = None
    leverage: float = 1.0                      # leveraged / inverse ETF factor (abs)
    sector: str | None = None
    themes: list[str] = []
    option: OptionSpec | None = None
    earnings_date: date | None = None
    thesis_event: str | None = None            # e.g. "CPI", "EARNINGS", "WASDE"
    created_at: datetime
    reference_price: float = Field(gt=0)       # price when the ticket was sent

    # --- thesis ticket fields (all required for opening trades)
    thesis: str = ""
    probability: float | None = None
    timeframe: date | None = None
    counterargument: str = ""
    invalidation: str = ""
    entry_trigger: str = ""
    time_limit_days: int | None = None
    size_math: str = ""
    red_team: RedTeamReport | None = None

    @property
    def opens_risk(self) -> bool:
        return self.action in ("open", "add")

    @property
    def is_option(self) -> bool:
        return self.option is not None

    def max_loss(self) -> float:
        """Dollar loss if the stop is hit (or premium lost for options)."""
        if self.option is not None:
            return self.option.max_loss_per_contract * self.option.contracts
        if self.stop is None:
            return float("inf")
        return abs(self.entry - self.stop) * self.quantity

    def notional(self) -> float:
        if self.option is not None:
            return abs(self.option.net_delta) * 100 * self.option.underlying_price * self.option.contracts
        return self.entry * self.quantity

    def cost(self) -> float:
        if self.option is not None:
            return self.option.debit_per_contract * self.option.contracts
        return self.entry * self.quantity


# ---------------------------------------------------------------- state
class Position(Model):
    symbol: str
    instrument: Instrument
    quantity: float
    avg_price: float
    market_price: float
    stop: float | None = None
    max_loss_remaining: float | None = None    # options: premium still at risk
    sector: str | None = None
    themes: list[str] = []
    lookthrough: dict[str, float] = {}         # theme -> fraction of fund (index ETFs)
    is_hedge: bool = False

    @property
    def value(self) -> float:
        return self.quantity * self.market_price

    @property
    def open_risk(self) -> float:
        if self.max_loss_remaining is not None:
            return self.max_loss_remaining
        if self.stop is None:
            return self.value
        return max(0.0, (self.market_price - self.stop) * self.quantity)


class TierStatus(str, Enum):
    ACTIVE = "active"
    DERISK = "derisk"        # LOW drawdown >10%: only risk-reducing tickets
    SIZE_CUT = "size_cut"    # informational; engine derives size cuts from drawdown
    HALTED = "halted"        # MEDIUM drawdown >20%, review required
    KILLED = "killed"        # HIGH drawdown >35% or global kill switch
    REVIEW = "review"


class ClosedTrade(Model):
    risk_pct: float
    pnl: float


class TierState(Model):
    name: TierName
    equity: float
    cash: float
    unit_value: float
    peak_unit_value: float
    prior_close_unit_value: float
    status: TierStatus = TierStatus.ACTIVE
    killed_at: datetime | None = None
    daily_loss_breached_prev_day: bool = False
    last_closed_trade: ClosedTrade | None = None
    live_months: int = 0
    is_live: bool = False
    positions: list[Position] = []

    @property
    def drawdown(self) -> float:
        return max(0.0, 1.0 - self.unit_value / self.peak_unit_value)

    @property
    def daily_loss(self) -> float:
        return max(0.0, 1.0 - self.unit_value / self.prior_close_unit_value)

    def position(self, symbol: str) -> Position | None:
        return next((p for p in self.positions if p.symbol == symbol), None)


class ScheduledEvent(Model):
    name: str                 # FOMC, CPI, NFP, PCE, EIA_PETROLEUM_WEEKLY, WASDE...
    at: datetime


class Quote(Model):
    symbol: str
    bid: float
    ask: float
    last: float
    timestamp: datetime

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


class PortfolioState(Model):
    tiers: dict[TierName, TierState]
    global_kill: bool = False
    regime: Literal["benign", "caution", "hostile"]
    stress_projected_loss: float = 0.0
    events: list[ScheduledEvent] = []
    calendar_gaps: list[str] = []      # event types with unknown upcoming dates (fail closed)
    rollout_phase: int = 1

    @property
    def total_equity(self) -> float:
        return sum(t.equity for t in self.tiers.values())
