"""HIGH tier setups, Phase A (approved rules).

H1 theme equity     Stock in a theme the discovery engine flagged (>= 3 independent
                    signal families accelerating) that passed the price check
                    (valuation, coverage, media saturation). Needs price
                    confirmation: close > SMA50 or a breakout above the prior 50-day
                    high. Stop 3xATR (at least 2xATR). Half off at 3R, then trail.
H2 defined-risk     Long call/put, or a debit spread when a single option costs more
     option         than the risk budget. 60-180 DTE, OI >= 500, bid/ask <= 10% of
                    mid, long-option |delta| 0.30-0.60. Max loss = premium <= 2% of tier.
H3 catalyst         Same option rules, but the expiry must be after a dated catalyst
                    (FDA decision, contract award...). Premium counts as full risk.
Regime: no new bullish HIGH entries in a hostile regime (the risk engine also blocks this).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import pandas as pd

from trader import indicators as ind
from trader.config import Limits, TierName
from trader.models import OptionSpec, PortfolioState
from trader.risk import sizing
from trader.risk.sizing import atr_stop
from trader.scanners.common import Candidate, SymbolInfo, Universe, size_stock, upto

TIER = TierName.HIGH
BULLISH = {"long_call", "call_debit_spread"}


@dataclass(frozen=True)
class ThemeFlag:
    """Output of the discovery engine (built later); one per flagged theme."""
    theme: str
    signal_families: frozenset[str]          # e.g. {"patents", "github", "capex", "grants"}
    price_check_passed: bool
    note: str = ""


def theme_ok(limits: Limits, flag: ThemeFlag | None) -> tuple[bool, str]:
    if flag is None:
        return False, "theme not flagged"
    need = limits.discovery.min_independent_signal_families
    if len(flag.signal_families) < need:
        return False, f"theme '{flag.theme}' has {len(flag.signal_families)} signal families < {need}"
    if not flag.price_check_passed:
        return False, f"theme '{flag.theme}' failed the price check (already priced in)"
    return True, ""


# ------------------------------------------------------------------ H1
def scan_h1(limits: Limits, uni: Universe, state: PortfolioState, info: SymbolInfo, df: pd.DataFrame,
            flags: dict[str, ThemeFlag]) -> tuple[Candidate | None, str]:
    rules = limits.tiers.HIGH.setups["H1_theme_equity"]
    if state.regime == "hostile":
        return None, "hostile regime: no new HIGH longs"
    hu = uni.high_universe
    if info.earnings_date is None:
        return None, "earnings date unknown (fail closed)"
    if len(df) < 60:
        return None, "not enough history"
    px = float(df["close"].iloc[-1])
    if px < hu.min_price or ind.adv_usd(df) < hu.min_adv_usd:
        return None, "below HIGH liquidity floor"
    flagged = [flags[t] for t in info.themes if t in flags]
    good = [f for f in flagged if theme_ok(limits, f)[0]]
    if not good:
        reasons = [theme_ok(limits, f)[1] for f in flagged] or ["no flagged theme"]
        return None, "; ".join(reasons)
    c = df["close"]
    s50 = float(ind.sma(c, 50).iloc[-1])
    prior_high = float(df["high"].iloc[-51:-1].max())
    breakout = px > prior_high
    if not (px > s50 or breakout):
        return None, "no price confirmation"
    a = float(ind.atr(df).iloc[-1])
    entry = px
    stop = atr_stop(entry, a, rules.stop_atr, rules.min_stop_atr)
    size = size_stock(limits, state, TIER, entry, stop)
    if size.shares <= 0:
        return None, "size rounds to zero"
    target = round(entry + rules.target_r * (entry - stop), 2)
    return Candidate(
        tier=TIER, setup="H1_theme_equity", symbol=info.symbol, instrument="stock",
        entry=round(entry, 2), stop=round(stop, 2), target=target, quantity=size.shares,
        time_limit_days=rules.time_limit_days,
        entry_trigger=f"Limit near {entry:.2f}; " + ("breakout above 50-day high" if breakout else "above SMA50"),
        invalidation=f"Daily close below {stop:.2f}, or the theme's signals stop accelerating",
        size_math=size.math,
        exit_plan=f"Sell half at {target:.2f} ({rules.target_r:g}R); trail the rest at {rules.trail_atr:g}xATR",
        signals={"themes": [f.theme for f in good],
                 "signal_families": {f.theme: sorted(f.signal_families) for f in good},
                 "sma50": s50, "prior_50d_high": prior_high, "atr20": a},
        themes=list(info.themes), sector=info.sector, earnings_date=info.earnings_date), ""


# ------------------------------------------------------------------ options
@dataclass(frozen=True)
class OptionQuote:
    expiry: date
    strike: float
    right: str               # C | P
    bid: float
    ask: float
    delta: float
    open_interest: int

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    def liquid(self, max_spread: float, min_oi: int) -> bool:
        return self.bid > 0 and self.mid > 0 and (self.ask - self.bid) / self.mid <= max_spread \
            and self.open_interest >= min_oi


def option_budget(limits: Limits, state: PortfolioState) -> tuple[float, list[str]]:
    t = state.tiers[TIER]
    risk, notes = sizing.allowed_risk_pct(limits, t, state)
    return t.equity * risk, notes


def select_option(limits: Limits, uni: Universe, state: PortfolioState, chain: list[OptionQuote],
                  asof: date, underlying: float, bullish: bool,
                  min_expiry: date | None = None) -> tuple[OptionSpec | None, str]:
    """Pick a long option, or a debit spread if the single option exceeds the budget.

    Picks the expiry nearest the target DTE within the allowed window (and after
    `min_expiry` for catalysts), the long strike nearest the target delta, and for
    spreads the nearest short strike that brings the debit within budget.
    """
    r = limits.tiers.HIGH.options
    budget, _ = option_budget(limits, state)
    right = "C" if bullish else "P"
    liquid = [q for q in chain if q.right == right and q.liquid(r.max_spread_pct_of_mid, r.min_open_interest)]
    expiries = sorted({q.expiry for q in liquid
                       if r.min_dte <= (q.expiry - asof).days <= r.max_dte
                       and (min_expiry is None or q.expiry >= min_expiry)},
                      key=lambda e: abs((e - asof).days - uni.params.option_target_dte))
    if not expiries:
        return None, "no liquid expiry in the allowed DTE window"
    for exp in expiries:
        legs = sorted((q for q in liquid if q.expiry == exp), key=lambda q: q.strike)
        dte = (exp - asof).days
        longs = sorted((q for q in legs if r.long_delta_min <= abs(q.delta) <= r.long_delta_max),
                       key=lambda q: abs(abs(q.delta) - uni.params.option_target_delta))
        for lg in longs:
            cost = lg.ask * 100
            if cost <= budget:
                n = math.floor(budget / cost)
                return OptionSpec(structure="long_call" if bullish else "long_put", expiry=exp, dte=dte,
                                  contracts=n, debit_per_contract=round(cost, 2),
                                  max_loss_per_contract=round(cost, 2), net_delta=lg.delta,
                                  underlying_price=underlying, open_interest=lg.open_interest,
                                  bid=lg.bid, ask=lg.ask, defined_risk=True), \
                    f"long {right} {lg.strike:g} {exp}: ${cost:.2f}/contract x {n} <= budget ${budget:.2f}"
            # debit spread: sell the nearest further-OTM strike that fits the budget
            shorts = [q for q in legs if (q.strike > lg.strike if bullish else q.strike < lg.strike)]
            shorts.sort(key=lambda q: abs(q.strike - lg.strike))
            for sh in shorts:
                debit = (lg.ask - sh.bid) * 100           # pay ask, receive bid: conservative
                width = abs(sh.strike - lg.strike) * 100
                bid = max(0.0, lg.bid - sh.ask)
                ask = lg.ask - sh.bid
                combo_mid = (bid + ask) / 2
                if combo_mid <= 0 or (ask - bid) / combo_mid > r.max_spread_pct_of_mid:
                    continue                              # legs liquid, but the combo isn't
                if 0 < debit <= budget and debit < width:
                    n = math.floor(budget / debit)
                    return OptionSpec(
                        structure="call_debit_spread" if bullish else "put_debit_spread", expiry=exp,
                        dte=dte, contracts=n, debit_per_contract=round(debit, 2),
                        max_loss_per_contract=round(debit, 2), net_delta=lg.delta - sh.delta,
                        underlying_price=underlying, open_interest=min(lg.open_interest, sh.open_interest),
                        bid=round(bid, 2), ask=round(ask, 2), defined_risk=True), \
                        (f"{right} debit spread {lg.strike:g}/{sh.strike:g} {exp}: ${debit:.2f}/spread "
                         f"x {n} <= budget ${budget:.2f} (single option ${cost:.2f} was over budget)")
    return None, f"nothing fits the ${budget:.2f} premium budget"


def scan_h2(limits, uni, state, info: SymbolInfo, chain, asof, underlying: float, bullish: bool,
            flags: dict[str, ThemeFlag], setup="H2_defined_risk_option", min_expiry=None,
            catalyst: str | None = None) -> tuple[Candidate | None, str]:
    if bullish and state.regime == "hostile":
        return None, "hostile regime: no new bullish HIGH entries"
    if setup == "H2_defined_risk_option":
        good = [t for t in info.themes if t in flags and theme_ok(limits, flags[t])[0]]
        if not good:
            return None, "no flagged theme passing the checks"
    spec, why = select_option(limits, uni, state, chain, asof, underlying, bullish, min_expiry)
    if spec is None:
        return None, why
    r = limits.tiers.HIGH.options
    rules = limits.tiers.HIGH.setups[setup]
    total = spec.max_loss_per_contract * spec.contracts
    return Candidate(
        tier=TIER, setup=setup, symbol=info.symbol,
        instrument="long_option" if spec.structure.startswith("long") else "debit_spread",
        entry=round(spec.debit_per_contract / 100, 2), stop=None,
        target=round(spec.debit_per_contract / 100 * (1 + r.take_half_at_gain), 2),
        quantity=spec.contracts, time_limit_days=min(rules.time_limit_days, spec.dte - r.close_at_dte),
        entry_trigger=f"Limit at or below mid; {why}",
        invalidation=(f"Premium is the stop (max loss ${total:.2f}); close at {r.close_at_dte} DTE"
                      + (f"; thesis void if {catalyst} is cancelled or delayed past expiry" if catalyst else "")),
        size_math=f"budget = ${option_budget(limits, state)[0]:.2f}; {why}; max loss ${total:.2f}",
        exit_plan=f"Take half at +{r.take_half_at_gain:.0%}; close everything at {r.close_at_dte} DTE",
        signals={"selection": why}, themes=list(info.themes), sector=info.sector,
        earnings_date=info.earnings_date, option=spec,
        thesis_event=catalyst), ""


def scan_h3(limits, uni, state, info, chain, asof, underlying, bullish, catalyst: str,
            catalyst_date: date) -> tuple[Candidate | None, str]:
    """Catalyst option: expiry at least a week after the event."""
    from datetime import timedelta
    return scan_h2(limits, uni, state, info, chain, asof, underlying, bullish, {},
                   setup="H3_catalyst_option", min_expiry=catalyst_date + timedelta(days=7),
                   catalyst=catalyst)


def scan_high(limits: Limits, uni: Universe, state: PortfolioState, asof: date,
              prices: dict[str, pd.DataFrame], infos: dict[str, SymbolInfo],
              flags: dict[str, ThemeFlag]) -> tuple[list[Candidate], list[str]]:
    cands, log = [], []
    held = {p.symbol for p in state.tiers[TIER].positions}
    for sym, df in prices.items():
        info = infos.get(sym)
        if info is None or info.kind != "stock" or sym in held:
            continue
        c, why = scan_h1(limits, uni, state, info, upto(df, asof), flags)
        if c:
            cands.append(c)
        elif why:
            log.append(f"{sym}: {why}")
    return cands, log
