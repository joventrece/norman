"""Config tampering tests and property-based sizing tests."""
from __future__ import annotations

import copy

import pytest
import yaml
from hypothesis import given, settings, strategies as st
from pydantic import ValidationError

from conftest import NOW, make_ticket, quote, tier_state
from trader.config import DEFAULT_PATH, Limits, TierName
from trader.models import PortfolioState
from trader.risk.engine import RiskEngine
from trader.risk.sizing import atr_stop, size_position


@pytest.fixture
def raw():
    return yaml.safe_load(DEFAULT_PATH.read_text())


def set_path(d, path, value):
    keys = path.split(".")
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def test_shipped_config_is_valid(raw):
    Limits.model_validate(raw)


# The config can tighten limits but never loosen them past your spec.
@pytest.mark.parametrize("path,value", [
    ("tiers.MEDIUM.risk_per_trade", 0.02),
    ("tiers.MEDIUM.max_positions", 9),
    ("tiers.MEDIUM.max_position_pct", 0.15),
    ("tiers.MEDIUM.drawdown_halt", 0.25),
    ("tiers.HIGH.risk_per_trade", 0.03),
    ("tiers.HIGH.daily_loss_limit", 0.05),
    ("tiers.HIGH.drawdown_kill", 0.40),
    ("tiers.HIGH.phase_b.min_tier_equity", 5000),
    ("tiers.HIGH.phase_b.min_live_months", 3),
    ("tiers.LOW.min_cash", 0.04),
    ("tiers.LOW.allow_leverage", True),
    ("tiers.MEDIUM.allow_short", True),
    ("tiers.MEDIUM.max_inverse_leverage", 2.0),
    ("tiers.HIGH.allowed_option_structures", ["long_call", "naked_put"]),
    ("execution.allow_market_orders", True),
    ("execution.reconcile_before_retry", False),
    ("approvals.ticket_ttl_minutes", 60),
    ("approvals.max_price_move_from_ticket", 0.02),
    ("portfolio.tail_hedge.annual_budget", 0.03),
    ("portfolio.no_averaging_down", False),
    ("portfolio.theme_cap", 1.5),
    ("allocation.targets", {"LOW": 0.5, "MEDIUM": 0.3, "HIGH": 0.3}),
    ("discovery.min_independent_signal_families", 2),
    ("journal.retire_strategy_min_trades", 10),
    ("rollout.phase2_min_tickets", 5),
    ("process.require_red_team", False),
    ("mode", "live"),     # live requires rollout.phase >= 3
])
def test_config_cannot_loosen_limits(raw, path, value):
    bad = copy.deepcopy(raw)
    set_path(bad, path, value)
    with pytest.raises(ValidationError):
        Limits.model_validate(bad)


def test_unknown_config_key_rejected(raw):
    bad = copy.deepcopy(raw)
    bad["tiers"]["HIGH"]["max_risk_per_trade"] = 0.05   # typo'd key must not be silently ignored
    with pytest.raises(ValidationError):
        Limits.model_validate(bad)


def test_low_sleeves_must_sum_to_one(raw):
    bad = copy.deepcopy(raw)
    bad["tiers"]["LOW"]["sleeves"]["VTI"]["weight"] = 0.30
    with pytest.raises(ValidationError):
        Limits.model_validate(bad)


def test_stress_block_must_be_at_least_alert(raw):
    bad = copy.deepcopy(raw)
    bad["portfolio"]["stress_test"]["block_loss"] = 0.10
    with pytest.raises(ValidationError):
        Limits.model_validate(bad)


# ------------------------------------------------------------ sizing
def test_sizing_example_from_proposal():
    # $100 stock, 2xATR stop of $5 on a $10,500 tier: risk allows 21 shares,
    # the 10% cap allows 10, so the cap binds and actual risk is $50.
    r = size_position(10500, 0.01, 100, 95, 0.10)
    assert (r.shares, r.binding, r.risk_dollars) == (10, "concentration", 50)
    assert "floor" in r.math


def test_sizing_zero_on_bad_inputs():
    assert size_position(10500, 0.01, 100, 101, 0.10).shares == 0
    assert size_position(10500, 0.0, 100, 95, 0.10).shares == 0


def test_atr_stop_never_tighter_than_minimum():
    assert atr_stop(100, 2, 2.0, 1.5) == 96
    assert atr_stop(100, 2, 2.0, 1.5, swing_low=90) == 90
    assert atr_stop(100, 2, 1.0, 1.5) == 97


@settings(max_examples=500)
@given(equity=st.floats(1000, 1e6), risk=st.floats(0.001, 0.02),
       entry=st.floats(1, 2000), stop_frac=st.floats(0.005, 0.5), cap=st.floats(0.01, 0.25))
def test_sizing_never_exceeds_risk_or_cap(equity, risk, entry, stop_frac, cap):
    stop = entry * (1 - stop_frac)
    r = size_position(equity, risk, entry, stop, cap)
    assert r.risk_dollars <= equity * risk + 1e-6
    assert r.position_dollars <= equity * cap + 1e-6
    assert r.shares >= 0


@settings(max_examples=300, deadline=None)
@given(qty=st.integers(1, 200), entry=st.floats(5, 500), stop_frac=st.floats(0.01, 0.3),
       equity=st.floats(2000, 50000), regime=st.sampled_from(["benign", "caution", "hostile"]),
       dd=st.floats(0, 0.3))
def test_any_approved_medium_ticket_respects_limits(qty, entry, stop_frac, equity, regime, dd):
    """Fuzz: whatever the engine approves must satisfy the hard limits."""
    from trader.config import load_limits
    limits = load_limits()
    engine = RiskEngine(limits)
    stop = round(entry * (1 - stop_frac), 2)
    t = make_ticket(quantity=qty, entry=entry, stop=stop, reference_price=entry)
    tiers = {
        TierName.LOW: tier_state(TierName.LOW, 21000),
        TierName.MEDIUM: tier_state(TierName.MEDIUM, equity, unit_value=1 - dd),
        TierName.HIGH: tier_state(TierName.HIGH, 3500),
    }
    s = PortfolioState(tiers=tiers, regime=regime, rollout_phase=2)
    d = engine.check(t, s, quote("ABC", entry), NOW)
    if d.approved:
        cfg = limits.tiers.MEDIUM
        base = cfg.drawdown_size_cut.risk_per_trade if dd >= cfg.drawdown_size_cut.at else cfg.risk_per_trade
        assert dd < cfg.drawdown_halt
        assert t.max_loss() <= equity * base * limits.regime.multipliers[regime] + 0.01
        assert t.cost() <= equity * cfg.max_position_pct + 0.01
