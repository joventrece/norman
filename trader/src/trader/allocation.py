"""Tier-level contributions and full rebalancing (decisions A and Q13).

- Each deposit goes to the most underweight tier first (rebalance with new cash).
- If no tier is underweight, split by target weights (60/30/10).
- A tier in halt / kill / review / de-risk, or past its drawdown limit, gets
  no new money (Proposal A); its share is re-spread over the healthy tiers.
- Full rebalance (selling) only if a tier is more than 7 percentage points
  from target; it only trims overweight tiers into healthy underweight ones.
"""
from __future__ import annotations

from dataclasses import dataclass

from trader.config import Limits, TierName
from trader.models import TierState, TierStatus

BLOCKED = {TierStatus.HALTED, TierStatus.KILLED, TierStatus.REVIEW, TierStatus.DERISK}


def healthy(limits: Limits, t: TierState) -> bool:
    if t.status in BLOCKED:
        return False
    if t.name == TierName.MEDIUM and t.drawdown >= limits.tiers.MEDIUM.drawdown_halt - 1e-9:
        return False
    if t.name == TierName.HIGH and t.drawdown >= limits.tiers.HIGH.drawdown_kill - 1e-9:
        return False
    return True


@dataclass(frozen=True)
class Split:
    amounts: dict[TierName, float]
    reason: str


def allocate_contribution(limits: Limits, tiers: dict[TierName, TierState], amount: float) -> Split:
    if amount <= 0:
        raise ValueError("contribution must be positive")
    w = limits.allocation.targets
    eligible = [n for n, t in tiers.items() if healthy(limits, t)] if limits.allocation.block_inflows_to_halted_tier \
        else list(tiers)
    if not eligible:
        raise ValueError("no healthy tier can receive the contribution; hold it as cash and review")
    total = sum(t.equity for t in tiers.values())
    out = {n: 0.0 for n in tiers}
    left = amount

    if total > 0:
        gap = {n: w[n] - tiers[n].equity / total for n in eligible}          # percentage points
        under = sorted((n for n in eligible if gap[n] > 1e-9), key=lambda n: -gap[n])
        if under:
            for n in under:
                need = w[n] * (total + amount) - tiers[n].equity
                give = min(left, max(0.0, need))
                out[n] += give
                left -= give
                if left <= 1e-9:
                    break
            reason = "most underweight first: " + ", ".join(f"{n.value} {gap[n]:+.1%}" for n in under)
        else:
            reason = "no tier underweight: split by target"
    else:
        reason = "first deposit: split by target"
    if left > 1e-9:
        wsum = sum(w[n] for n in eligible)
        for n in eligible:
            out[n] += left * w[n] / wsum
    skipped = [n.value for n in tiers if n not in eligible]
    if skipped:
        reason += f"; skipped (not healthy): {', '.join(skipped)}"
    return Split({n: round(v, 2) for n, v in out.items()}, reason)


@dataclass(frozen=True)
class RebalanceProposal:
    needed: bool
    drift: dict[TierName, float]
    transfers: list[tuple[TierName, TierName, float]]     # (from, to, dollars)
    notes: list[str]


def full_rebalance(limits: Limits, tiers: dict[TierName, TierState]) -> RebalanceProposal:
    w = limits.allocation.targets
    total = sum(t.equity for t in tiers.values())
    drift = {n: tiers[n].equity / total - w[n] for n in tiers}
    trigger = limits.allocation.rebalance_drift_pp
    if not any(abs(d) > trigger + 1e-12 for d in drift.values()):
        return RebalanceProposal(False, drift, [], [])
    over = {n: drift[n] * total for n in tiers if drift[n] > 0}
    under = {n: -drift[n] * total for n in tiers if drift[n] < 0
             and (healthy(limits, tiers[n]) or not limits.allocation.rebalance_trim_only_into_healthy)}
    notes = [f"{n.value} drift {drift[n]:+.1%}" for n in tiers]
    blocked = [n.value for n in tiers if drift[n] < 0 and n not in under]
    if blocked:
        notes.append(f"not refilled (not healthy, review first): {', '.join(blocked)}")
    transfers = []
    for src in sorted(over, key=lambda n: -over[n]):
        for dst in sorted(under, key=lambda n: -under[n]):
            amt = min(over[src], under[dst])
            if amt > 0.005:
                transfers.append((src, dst, round(amt, 2)))
                over[src] -= amt
                under[dst] -= amt
    if limits.allocation.flag_tax_before_rebalance:
        notes.append("selling in a taxable account: tax impact must be reviewed before approval")
    return RebalanceProposal(True, drift, transfers, notes)
