"""Extend young funds back in time with an older proxy's returns.

Before the fund's first date, each bar is the proxy's bar scaled so the two
series join exactly on the first overlapping day. `coverage()` reports what
fraction of a spliced series is proxy rather than the real fund.
"""
from __future__ import annotations

import pandas as pd

COLS = ["open", "high", "low", "close", "volume", "close_adj"]


def tbill_index(dgs3mo: pd.Series, dates: pd.DatetimeIndex, start_value: float = 100.0) -> pd.DataFrame:
    """Synthetic T-bill total-return index from the 3-month yield (percent, annualized)."""
    y = dgs3mo.reindex(dates, method="ffill").fillna(0.0) / 100.0
    daily = (1 + y) ** (1 / 252) - 1
    level = start_value * (1 + daily).cumprod()
    return pd.DataFrame({"open": level, "high": level, "low": level, "close": level,
                         "volume": 1e9, "close_adj": level}, index=dates)


def splice(target: pd.DataFrame | None, proxy: pd.DataFrame) -> pd.DataFrame:
    """Return target, extended backwards with scaled proxy bars."""
    if target is None or target.empty:
        return proxy[COLS].copy()
    first = target.index[0]
    overlap = proxy.index[proxy.index >= first]
    if len(overlap) == 0:
        return target
    join = overlap[0]
    scale_px = float(target["close"].iloc[0]) / float(proxy.loc[join, "close"])
    scale_adj = float(target["close_adj"].iloc[0]) / float(proxy.loc[join, "close_adj"])
    before = proxy[proxy.index < first][COLS].copy()
    for c in ("open", "high", "low", "close"):
        before[c] *= scale_px
    before["close_adj"] *= scale_adj
    return pd.concat([before, target[COLS]])


def build(prices: dict[str, pd.DataFrame], proxies: dict[str, list[str]],
          dgs3mo: pd.Series | None, calendar: pd.DatetimeIndex) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Apply every proxy chain. Returns (prices, provenance: symbol -> 'real since X; proxy A before')."""
    out = dict(prices)
    notes: dict[str, str] = {}
    for sym, chain in proxies.items():
        series = out.get(sym)
        used = []
        for px in chain:
            if px == "TBILL":
                if dgs3mo is None:
                    continue
                src = tbill_index(dgs3mo, calendar)
            else:
                src = prices.get(px)
                if src is None:
                    continue
            before = None if series is None else series.index[0]
            series = splice(series, src)
            if before is None or series.index[0] < before:
                used.append(px)
        if series is not None:
            out[sym] = series
            real = prices.get(sym)
            notes[sym] = (f"real since {real.index[0].date()}" if real is not None else "no real data") + \
                (f"; proxied before by {' -> '.join(used)}" if used else "")
    return out, notes


def coverage(spliced: pd.DataFrame, real: pd.DataFrame | None, start, end) -> float:
    """Fraction of trading days in [start, end] that are real fund data (not proxy)."""
    w = spliced[(spliced.index >= pd.Timestamp(start)) & (spliced.index <= pd.Timestamp(end))]
    if w.empty:
        return 0.0
    if real is None or real.empty:
        return 0.0
    return float((w.index >= real.index[0]).mean())
