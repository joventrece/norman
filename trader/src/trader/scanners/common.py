"""Shared scanner pieces: universe config, candidates, sizing.

A Candidate is the mechanical half of a thesis ticket: setup, levels, trigger,
time limit and size (with the math shown). The thesis, probability,
counterargument and red-team review are added later by the research and
red-team agents; until then the risk engine rejects it as incomplete.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from trader.config import Limits, TierName
from trader.models import OptionSpec, PortfolioState, Ticket
from trader.risk import sizing

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_UNIVERSE = ROOT / "config" / "universe.yaml"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Commodity(Strict):
    cot: str
    inventories: list[str]
    inventory_bullish: str
    instruments: list[str]
    tags: list[str]


class HighUniverse(Strict):
    min_price: float
    min_adv_usd: float


class Params(Strict):
    rs_lookback_days: int
    rs_min_percentile: float
    pullback_lookback_days: int
    swing_low_days: int
    max_stop_atr: float
    base_min_days: int
    base_max_depth: float
    breakout_volume_mult: float
    cot_window_weeks: int
    cot_extreme_high: float
    cot_extreme_low: float
    inventory_z: float
    m3_min_signals: int
    option_target_dte: int
    option_target_delta: float


class Universe(Strict):
    commodities: dict[str, Commodity]
    index_hedges: dict[str, str]
    high_universe: HighUniverse
    params: Params


def load_universe(path: Path | str = DEFAULT_UNIVERSE) -> Universe:
    return Universe.model_validate(yaml.safe_load(Path(path).read_text()))


@dataclass(frozen=True)
class SymbolInfo:
    """Per-symbol metadata the scanners need (from Sharadar TICKERS / earnings calendar)."""
    symbol: str
    kind: str                    # stock | etf | inverse_etf
    sector: str | None = None
    market_cap: float | None = None
    themes: tuple[str, ...] = ()
    earnings_date: date | None = None


@dataclass
class Candidate:
    tier: TierName
    setup: str
    symbol: str
    instrument: str
    entry: float
    stop: float | None
    target: float | None
    quantity: int
    time_limit_days: int
    entry_trigger: str
    invalidation: str
    size_math: str
    exit_plan: str
    signals: dict = field(default_factory=dict)
    themes: list[str] = field(default_factory=list)
    sector: str | None = None
    earnings_date: date | None = None
    option: OptionSpec | None = None
    thesis_event: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_draft_ticket(self, ticket_id: str, created_at: datetime, reference_price: float) -> Ticket:
        """Mechanical fields filled; thesis/probability/counterargument/red-team left for the agents."""
        return Ticket(
            id=ticket_id, tier=self.tier, setup=self.setup, symbol=self.symbol,
            instrument=self.instrument, action="open", side="buy", quantity=self.quantity,
            entry=self.entry, stop=self.stop, target=self.target, sector=self.sector,
            themes=list(self.themes), option=self.option, earnings_date=self.earnings_date,
            thesis_event=self.thesis_event, created_at=created_at, reference_price=reference_price,
            invalidation=self.invalidation, entry_trigger=self.entry_trigger,
            time_limit_days=self.time_limit_days, size_math=self.size_math,
        )


def upto(df: pd.DataFrame, asof: date) -> pd.DataFrame:
    return df[df.index <= pd.Timestamp(asof)]


def size_stock(limits: Limits, state: PortfolioState, tier: TierName, entry: float,
               stop: float) -> sizing.SizeResult:
    t = state.tiers[tier]
    risk, notes = sizing.allowed_risk_pct(limits, t, state)
    cap = sizing.max_position_pct(limits, t, state)
    res = sizing.size_position(t.equity, risk, entry, stop, cap)
    if notes:
        res = sizing.SizeResult(res.shares, res.risk_dollars, res.position_dollars, res.binding,
                                res.math + "; adjustments: " + ", ".join(notes))
    return res
