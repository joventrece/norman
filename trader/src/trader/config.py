"""Load and validate config/limits.yaml.

Every model forbids unknown keys and range-checks values, so a typo or an
out-of-range limit stops the agent at startup (fail closed).
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Pct = Field(ge=0.0, le=1.0)
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "limits.yaml"


class TierName(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Capital(Strict):
    starting_capital: float = Field(gt=0)
    monthly_contribution: float = Field(ge=0)


class Allocation(Strict):
    targets: dict[TierName, float]
    rebalance_drift_pp: float = Field(gt=0, lt=1)
    block_inflows_to_halted_tier: bool
    rebalance_trim_only_into_healthy: bool
    flag_tax_before_rebalance: bool

    @model_validator(mode="after")
    def _sum_to_one(self):
        if set(self.targets) != set(TierName):
            raise ValueError("allocation.targets must define LOW, MEDIUM and HIGH")
        if abs(sum(self.targets.values()) - 1.0) > 1e-9:
            raise ValueError("allocation.targets must sum to 1.0")
        return self


class StressTest(Strict):
    scenarios: list[str]
    alert_loss: float = Pct
    block_loss: float = Pct

    @model_validator(mode="after")
    def _order(self):
        if self.block_loss < self.alert_loss:
            raise ValueError("stress_test.block_loss must be >= alert_loss")
        return self


class TailHedge(Strict):
    annual_budget: float = Field(ge=0, le=0.015)
    funded_by: TierName
    instrument: str
    dte_target: int = Field(gt=0)
    long_strike_otm: float = Pct
    short_strike_otm: float = Pct
    cheap_vix_level: float
    buy_trigger_vix: float


class Portfolio(Strict):
    drawdown_basis: Literal["unit_value_nav"]
    theme_cap: float = Pct
    theme_lookthrough: Literal["full", "half", "exclude_low"]
    max_theme_open_risk: float = Pct
    ai_theme_tags: list[str]
    stress_test: StressTest
    tail_hedge: TailHedge
    no_averaging_down: Literal[True]
    no_widening_stops: Literal[True]
    no_size_up_after_losses: Literal[True]


class Regime(Strict):
    multipliers: dict[Literal["benign", "caution", "hostile"], float]
    trend_sma_days: int
    chop_efficiency_ratio_days: int
    chop_benign_above: float
    chop_hostile_below: float
    vix_caution_level: float
    vix_hostile_level: float
    vix_term_hostile_ratio: float
    vix_term_benign_ratio: float
    credit_sma_days: int
    credit_source: Literal["hyg_ief", "hy_oas"]
    trend_slope_days: int = Field(gt=0)
    index_symbol: str
    hostile_blocks_high_longs: bool

    @model_validator(mode="after")
    def _mults(self):
        m = self.multipliers
        if set(m) != {"benign", "caution", "hostile"}:
            raise ValueError("regime.multipliers needs benign, caution, hostile")
        if not (1.0 >= m["benign"] >= m["caution"] >= m["hostile"] >= 0):
            raise ValueError("regime multipliers must be 1 >= benign >= caution >= hostile >= 0")
        return self


class Blackouts(Strict):
    hours_before_report: float = Field(ge=0)
    global_events: list[str]
    tagged_events: dict[str, list[str]]
    earnings_blackout_trading_days: int = Field(ge=0)


class Execution(Strict):
    broker: Literal["schwab"]
    paper_broker: Literal["internal_simulator"]
    futures_route: Literal["manual", "ibkr"]
    order_type: Literal["limit"]
    limit_price: Literal["mid"]
    max_price_improvement: float = Field(ge=0, le=0.01)
    no_orders_before_et: str
    no_orders_after_et: str
    allow_market_orders: Literal[False]
    stop_order_type: Literal["stop_market_gtc", "stop_limit_gtc"]
    max_quote_age_seconds: int = Field(gt=0)
    reconcile_before_retry: Literal[True]
    tax_lot_method: str


class Approvals(Strict):
    channel: Literal["telegram"]
    ticket_ttl_minutes: int = Field(gt=0, le=30)
    max_price_move_from_ticket: float = Field(gt=0, le=0.01)
    send_windows_et: list[tuple[str, str]]
    token_refresh_reminder_hours: int = Field(gt=0)


class LLM(Strict):
    provider: str
    monthly_spend_cap_usd: float = Field(ge=0)


class KillSwitch(Strict):
    flatten_immediately: list[TierName]
    flatten_requires_second_confirm: list[TierName]


class Sleeve(Strict):
    weight: float = Pct
    kind: Literal["equity", "bond", "gold", "managed_futures", "cash"]
    themes: list[str]


class TrendFilter(Strict):
    applies_to_kind: Literal["equity"]
    sma_days: int
    band: float = Pct
    reduced_weight_factor: float = Pct
    evaluate: Literal["month_end"]
    emergency_below_sma: float = Pct


class SetupRules(Strict):
    stop_atr: float | None = Field(default=None, gt=0)
    min_stop_atr: float | None = Field(default=None, gt=0)
    target_r: float | None = Field(default=None, gt=0)
    trail_atr: float | None = Field(default=None, gt=0)
    time_limit_days: int = Field(gt=0)


class TierBase(Strict):
    benchmark: str
    allowed_instruments: list[str]
    allow_leverage: Literal[False]
    allow_short: Literal[False]
    allow_inverse_etf: bool
    allow_options: bool


class LowTier(TierBase):
    min_cash: float = Field(ge=0.05, le=1.0)
    cash_equivalents: list[str]
    max_drawdown_derisk: float = Pct
    sleeves: dict[str, Sleeve]
    trend_filter: TrendFilter
    sleeve_rebalance_relative_band: float = Pct
    sleeve_rebalance_check: Literal["monthly", "quarterly"]

    @model_validator(mode="after")
    def _low_rules(self):
        if abs(sum(s.weight for s in self.sleeves.values()) - 1.0) > 1e-9:
            raise ValueError("LOW sleeve weights must sum to 1.0")
        cash = sum(s.weight for s in self.sleeves.values() if s.kind == "cash")
        if cash + 1e-12 < self.min_cash:
            raise ValueError("LOW cash sleeve weight is below min_cash")
        if set(self.allowed_instruments) != {"etf"} or self.allow_options or self.allow_inverse_etf:
            raise ValueError("LOW tier may hold ETFs only")
        return self


class Universe(Strict):
    min_price: float
    min_adv_usd: float
    min_market_cap_usd: float


class DrawdownCut(Strict):
    at: float = Pct
    risk_per_trade: float = Pct


class HalfSize(Strict):
    risk_per_trade: float = Pct
    max_position_pct: float = Pct


class MediumTier(TierBase):
    max_inverse_leverage: float = Field(ge=0, le=1.0)
    inverse_only_in_regime: Literal["hostile", "caution", "any"]
    risk_per_trade: float = Field(gt=0, le=0.01)
    max_positions: int = Field(gt=0, le=8)
    max_position_pct: float = Field(gt=0, le=0.10)
    max_sector_pct: float = Pct
    max_open_risk: float = Pct
    drawdown_size_cut: DrawdownCut
    drawdown_halt: float = Field(gt=0, le=0.20)
    universe: Universe
    earnings_hold_max_gap_loss: float = Pct
    setups: dict[str, SetupRules]
    phase3_half_size: HalfSize

    @model_validator(mode="after")
    def _medium_rules(self):
        if self.drawdown_size_cut.risk_per_trade > self.risk_per_trade:
            raise ValueError("drawdown size cut cannot increase risk")
        if self.drawdown_size_cut.at >= self.drawdown_halt:
            raise ValueError("drawdown size cut must trigger before the halt")
        return self


class OptionRules(Strict):
    min_dte: int = Field(gt=0)
    max_dte: int = Field(gt=0)
    long_delta_min: float = Pct
    long_delta_max: float = Pct
    min_open_interest: int = Field(ge=0)
    max_spread_pct_of_mid: float = Pct
    take_half_at_gain: float = Field(gt=0)
    close_at_dte: int = Field(ge=0)


class PhaseB(Strict):
    min_tier_equity: float = Field(ge=10000)
    min_live_months: int = Field(ge=6)


class HighTier(TierBase):
    allowed_option_structures: list[
        Literal["long_call", "long_put", "call_debit_spread", "put_debit_spread"]
    ]
    risk_per_trade: float = Field(gt=0, le=0.02)
    max_positions: int = Field(gt=0)
    max_position_pct: float = Pct
    max_open_risk: float = Pct
    daily_loss_limit: float = Field(gt=0, le=0.04)
    daily_loss_next_day_risk_factor: float = Pct
    drawdown_kill: float = Field(gt=0, le=0.35)
    kill_cooloff_days: int = Field(ge=0)
    options: OptionRules
    setups: dict[str, SetupRules]
    phase_b: PhaseB


class Tiers(Strict):
    LOW: LowTier
    MEDIUM: MediumTier
    HIGH: HighTier


class Discovery(Strict):
    min_independent_signal_families: int = Field(ge=3)


class Process(Strict):
    ticket_required_fields: list[str]
    require_red_team: Literal[True]
    min_red_team_score: float
    mechanical_setups: list[str]
    mechanical_exempt_fields: list[Literal["probability", "timeframe", "target", "red_team"]]

    @model_validator(mode="after")
    def _mechanical_low_only(self):
        bad = [s for s in self.mechanical_setups if not s.startswith("L_")]
        if bad:
            raise ValueError(f"only LOW-tier setups (L_*) may be mechanical: {bad}")
        return self


class Journal(Strict):
    retire_strategy_min_trades: int = Field(ge=30)


class Rollout(Strict):
    phase: int = Field(ge=1, le=5)
    phase2_min_months: int = Field(ge=3)
    phase2_min_tickets: int = Field(ge=20)
    phase2_max_rule_violations: Literal[0]
    phase2_max_execution_bugs: Literal[0]


class Limits(Strict):
    version: int
    mode: Literal["paper", "live"]
    capital: Capital
    allocation: Allocation
    portfolio: Portfolio
    regime: Regime
    blackouts: Blackouts
    execution: Execution
    approvals: Approvals
    llm: LLM
    kill_switch: KillSwitch
    tiers: Tiers
    discovery: Discovery
    process: Process
    journal: Journal
    rollout: Rollout

    @model_validator(mode="after")
    def _live_gate(self):
        if self.mode == "live" and self.rollout.phase < 3:
            raise ValueError("mode: live requires rollout.phase >= 3")
        return self

    def tier(self, name: TierName | str):
        return getattr(self.tiers, TierName(name).value)


def load_limits(path: Path | str = DEFAULT_PATH) -> Limits:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return Limits.model_validate(raw)
