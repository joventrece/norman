"""Backtest metrics and the report (per tier and combined)."""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pandas as pd

from trader.backtest.engine import Result

BENCH = {"LOW": "AOR", "MEDIUM": "SPY", "HIGH": "QQQ"}


def perf(uv: pd.Series) -> dict:
    """Time-weighted performance from a unit-value series."""
    uv = uv[uv > 0].dropna()
    if len(uv) < 2:
        return {}
    r = uv.pct_change().dropna()
    years = len(uv) / 252
    dd = 1 - uv / uv.cummax()
    vol = float(r.std() * math.sqrt(252))
    return {"total_return": float(uv.iloc[-1] / uv.iloc[0] - 1),
            "cagr": float((uv.iloc[-1] / uv.iloc[0]) ** (1 / years) - 1) if years > 0 else float("nan"),
            "max_drawdown": float(dd.max()),
            "vol": vol,
            "sharpe_0rf": float(r.mean() * 252 / vol) if vol > 0 else float("nan"),
            "worst_day": float(r.min())}


def trade_stats(trades: list) -> dict:
    if not trades:
        return {"trades": 0}
    pnl = np.array([t.pnl for t in trades])
    r = np.array([t.r_multiple for t in trades])
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    return {"trades": len(trades),
            "win_rate": float((pnl > 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "expectancy_usd": float(pnl.mean()),
            "expectancy_r": float(r.mean()),
            "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
            "avg_days": float(np.mean([t.days for t in trades]))}


def benchmark(prices: dict[str, pd.DataFrame], symbol: str, dates: list) -> pd.Series | None:
    df = prices.get(symbol)
    if df is None:
        return None
    s = df["close_adj"].reindex(pd.DatetimeIndex(dates), method="ffill").dropna()
    return s / s.iloc[0] if len(s) else None


def report(res: Result, prices: dict[str, pd.DataFrame], retire_min_trades: int = 30,
           provenance: dict[str, str] | None = None) -> dict:
    idx = pd.DatetimeIndex(res.dates)
    out: dict = {"period": [str(res.dates[0]), str(res.dates[-1])], "tiers": {}}
    for k in ("LOW", "MEDIUM", "HIGH", "TOTAL"):
        uv = pd.Series(res.unit_value[k], index=idx)
        eq = pd.Series(res.equity[k], index=idx)
        row = {"final_equity": float(eq.iloc[-1]), "contributions": res.contributions[k],
               "market_gain": float(eq.iloc[-1] - res.contributions[k]), **perf(uv)}
        if k in BENCH:
            b = benchmark(prices, BENCH[k], res.dates)
            if b is not None and len(b) > 1:
                row["benchmark"] = {"symbol": BENCH[k], **perf(b)}
            row.update(trade_stats([t for t in res.trades if t.tier == k]))
        out["tiers"][k] = row
    by_setup = {}
    for s in sorted({t.setup for t in res.trades}):
        st = trade_stats([t for t in res.trades if t.setup == s])
        st["retire"] = st["trades"] >= retire_min_trades and st["expectancy_r"] < 0
        by_setup[s] = st
    out["setups"] = by_setup
    gains = pd.DataFrame([asdict(g) for g in res.realized]) if res.realized else pd.DataFrame(columns=["term", "gain"])
    out["realized_gains"] = {"short": float(gains.loc[gains["term"] == "short", "gain"].sum()),
                             "long": float(gains.loc[gains["term"] == "long", "gain"].sum())}
    out["costs_paid"] = res.costs_paid
    out["cash_interest"] = res.interest
    out["risk_engine_rejections"] = dict(sorted(res.rejections.items(), key=lambda kv: -kv[1]))
    total = sum(res.regime_counts.values()) or 1
    out["regime_share"] = {k: v / total for k, v in res.regime_counts.items()}
    out["events"] = res.events
    out["not_modeled"] = res.not_modeled
    if provenance:
        out["data_provenance"] = provenance
    return out


def to_markdown(rep: dict) -> str:
    pct = lambda x: f"{x:.1%}" if isinstance(x, float) and not math.isnan(x) else "-"
    lines = [f"# Backtest {rep['period'][0]} to {rep['period'][1]}", "",
             "| Tier | Final equity | Contributions | Market gain | CAGR (TWR) | Max DD | Benchmark CAGR | Benchmark max DD | Trades | Win rate | Expectancy (R) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["tiers"].items():
        b = r.get("benchmark") or {}
        nan = float("nan")
        traded = bool(r.get("trades"))
        lines.append(" | ".join([
            f"| {k}", f"${r['final_equity']:,.0f}", f"${r['contributions']:,.0f}", f"${r['market_gain']:,.0f}",
            pct(r.get("cagr", nan)), pct(r.get("max_drawdown", nan)),
            f"{pct(b['cagr'])} ({b['symbol']})" if b else "-", pct(b["max_drawdown"]) if b else "-",
            str(r.get("trades", "-")), pct(r["win_rate"]) if traded else "-",
            f"{r['expectancy_r']:.2f} |" if traded else "- |"]))
    if rep["setups"]:
        lines += ["", "| Setup | Trades | Win rate | Avg win | Avg loss | Expectancy (R) | Retire? |", "|---|---|---|---|---|---|---|"]
        for s, r in rep["setups"].items():
            lines.append(f"| {s} | {r['trades']} | {pct(r['win_rate'])} | ${r['avg_win']:,.0f} | ${r['avg_loss']:,.0f} | "
                         f"{r['expectancy_r']:.2f} | {'YES' if r['retire'] else 'no'} |")
    rg = rep["realized_gains"]
    lines += ["", f"Realized gains (pre-tax): short-term ${rg['short']:,.0f}, long-term ${rg['long']:,.0f}. "
              f"Trading costs paid: ${rep['costs_paid']:,.0f}. "
              f"T-bill interest on idle cash: ${rep.get('cash_interest', 0):,.0f}.",
              "", "Regime share: " + ", ".join(f"{k} {v:.0%}" for k, v in rep["regime_share"].items()),
              "", "Risk-engine rejections: " + (", ".join(f"{k} {v}" for k, v in rep["risk_engine_rejections"].items()) or "none")]
    if rep.get("data_provenance"):
        lines += ["", "Data provenance:"] + [f"- {k}: {v}" for k, v in rep["data_provenance"].items()]
    lines += ["", "Not modeled:"] + [f"- {x}" for x in rep["not_modeled"]]
    if rep["events"]:
        lines += ["", "Events (first 30):"] + [f"- {e}" for e in rep["events"][:30]]
    return "\n".join(lines)
