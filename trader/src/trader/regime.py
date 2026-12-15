"""Market regime model (approved rules, computed daily after the close).

Four inputs; the worst one sets the regime:

| Input   | benign                         | caution                         | hostile                      |
|---------|--------------------------------|---------------------------------|------------------------------|
| trend   | SPY > 200d SMA and SMA rising  | SPY > SMA, SMA flat/falling     | SPY < SMA                    |
| chop    | 14d efficiency ratio > 0.30    | 0.15 - 0.30                     | < 0.15                       |
| vol     | VIX/VIX3M < 0.95 and VIX < 20  | anything in between             | VIX/VIX3M > 1.0 or VIX > 28  |
| credit  | HYG/IEF above its 100d SMA     | -                               | below                        |

Curve shape (10y-2y) is reported for context but doesn't change the regime.
Missing or stale inputs raise; there is no "assume benign".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from trader.config import Limits

RANK = {"benign": 0, "caution": 1, "hostile": 2}
Label = str


class RegimeInputError(Exception):
    pass


@dataclass(frozen=True)
class Component:
    name: str
    label: Label
    value: float
    detail: str


@dataclass(frozen=True)
class RegimeReading:
    asof: date
    regime: Label
    multiplier: float
    components: tuple[Component, ...]
    context: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"asof": self.asof.isoformat(), "regime": self.regime, "multiplier": self.multiplier,
                "components": [c.__dict__ for c in self.components], "context": self.context}


def efficiency_ratio(close: pd.Series, n: int) -> float:
    """|net move over n days| / sum of |daily moves|. 1 = straight line, ~0 = chop."""
    w = close.iloc[-(n + 1):]
    path = w.diff().abs().sum()
    return float(abs(w.iloc[-1] - w.iloc[0]) / path) if path > 0 else 0.0


def _upto(s: pd.Series, asof: date, name: str, min_len: int) -> pd.Series:
    s = s.dropna()
    s = s[s.index <= pd.Timestamp(asof)]
    if len(s) < min_len:
        raise RegimeInputError(f"{name}: need {min_len} observations up to {asof}, have {len(s)}")
    return s


def trend_component(close: pd.Series, sma_days: int, slope_days: int) -> Component:
    sma = close.rolling(sma_days).mean()
    px, now, before = close.iloc[-1], sma.iloc[-1], sma.iloc[-1 - slope_days]
    if px < now:
        label = "hostile"
    elif now > before:
        label = "benign"
    else:
        label = "caution"
    return Component("trend", label, float(px / now - 1),
                     f"close {px:.2f} vs {sma_days}d SMA {now:.2f} ({px / now - 1:+.1%}); "
                     f"SMA {'rising' if now > before else 'flat/falling'} over {slope_days}d")


def chop_component(close: pd.Series, n: int, benign_above: float, hostile_below: float) -> Component:
    er = efficiency_ratio(close, n)
    label = "benign" if er > benign_above else "hostile" if er < hostile_below else "caution"
    return Component("chop", label, er, f"{n}d efficiency ratio {er:.2f}")


def vol_component(vix: float, vix3m: float, lim) -> Component:
    ratio = vix / vix3m
    r = lim.regime
    if ratio > r.vix_term_hostile_ratio or vix > r.vix_hostile_level:
        label = "hostile"
    elif ratio < r.vix_term_benign_ratio and vix < r.vix_caution_level:
        label = "benign"
    else:
        label = "caution"
    return Component("vol", label, ratio, f"VIX {vix:.2f}, VIX/VIX3M {ratio:.3f}")


def credit_component(series: pd.Series, sma_days: int, source: str) -> Component:
    sma = series.rolling(sma_days).mean()
    x, m = series.iloc[-1], sma.iloc[-1]
    if source == "hy_oas":       # spreads: WIDER than average is bad
        label = "hostile" if x > m else "benign"
        detail = f"HY OAS {x:.2f} vs {sma_days}d avg {m:.2f}"
    else:                        # HYG/IEF ratio: BELOW average is bad
        label = "hostile" if x < m else "benign"
        detail = f"HYG/IEF {x:.4f} vs {sma_days}d SMA {m:.4f}"
    return Component("credit", label, float(x / m - 1), detail)


def compute_regime(limits: Limits, asof: date, index_close: pd.Series, vix: pd.Series,
                   vix3m: pd.Series, credit: pd.Series, curve: pd.Series | None = None,
                   max_input_lag_days: int = 5) -> RegimeReading:
    """Pure function: all inputs are date-indexed series. `credit` is HYG/IEF ratio or HY OAS."""
    r = limits.regime
    need = r.trend_sma_days + r.trend_slope_days + 1
    close = _upto(index_close, asof, r.index_symbol, need)
    vix_s = _upto(vix, asof, "VIX", 1)
    vix3m_s = _upto(vix3m, asof, "VIX3M", 1)
    cred = _upto(credit, asof, "credit", r.credit_sma_days)
    for name, s in (("index", close), ("VIX", vix_s), ("VIX3M", vix3m_s), ("credit", cred)):
        lag = (pd.Timestamp(asof) - s.index[-1]).days
        if lag > max_input_lag_days:
            raise RegimeInputError(f"{name} last observation is {lag} days before {asof}")

    comps = (
        trend_component(close, r.trend_sma_days, r.trend_slope_days),
        chop_component(close, r.chop_efficiency_ratio_days, r.chop_benign_above, r.chop_hostile_below),
        vol_component(float(vix_s.iloc[-1]), float(vix3m_s.iloc[-1]), limits),
        credit_component(cred, r.credit_sma_days, r.credit_source),
    )
    regime = max((c.label for c in comps), key=RANK.__getitem__)
    ctx = {}
    if curve is not None and len(curve.dropna()):
        c = curve.dropna()
        c = c[c.index <= pd.Timestamp(asof)]
        if len(c):
            ctx["curve_10y2y"] = float(c.iloc[-1])
            ctx["curve_shape"] = "inverted" if c.iloc[-1] < 0 else "normal"
    return RegimeReading(asof, regime, r.multipliers[regime], comps, ctx)


def regime_history(limits: Limits, dates, **series) -> pd.DataFrame:
    """Regime for each date (for backtests and to see how often each label occurs)."""
    rows = []
    for d in dates:
        try:
            rd = compute_regime(limits, d, **series)
            rows.append({"date": d, "regime": rd.regime, **{c.name: c.label for c in rd.components}})
        except RegimeInputError:
            continue
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def regime_from_store(store, data_cfg, limits: Limits, now) -> RegimeReading:
    """Fail closed: refuses to compute if any input is stale."""
    from trader.data.pipeline import require_fresh
    r = limits.regime
    needed = [f"prices:{r.index_symbol}", "fred:VIXCLS", "fred:VXVCLS"]
    if r.credit_source == "hyg_ief":
        needed += ["prices:HYG", "prices:IEF"]
    else:
        needed += ["fred:BAMLH0A0HYM2"]
    require_fresh(store, data_cfg, now, needed)
    close = store.prices(r.index_symbol)["close_adj"]
    if r.credit_source == "hyg_ief":
        hyg, ief = store.prices("HYG")["close_adj"], store.prices("IEF")["close_adj"]
        credit = (hyg / ief).dropna()
    else:
        credit = store.series("fred", "BAMLH0A0HYM2")
    return compute_regime(limits, now.date(), close, store.series("fred", "VIXCLS"),
                          store.series("fred", "VXVCLS"), credit, store.series("fred", "T10Y2Y"))


def regime_frame(limits: Limits, index_close: pd.Series, vix: pd.Series, vix3m: pd.Series,
                 credit: pd.Series, max_input_lag_days: int = 5) -> pd.DataFrame:
    """Vectorized regime for every date in `index_close` (for backtests).

    Same rules as compute_regime(); a test checks they agree. Dates where any
    input is missing or older than `max_input_lag_days` get regime "unknown",
    which the backtester treats as "no new entries" (fail closed).
    """
    r = limits.regime
    c = index_close.dropna()
    idx = c.index
    sma = c.rolling(r.trend_sma_days).mean()
    rising = sma > sma.shift(r.trend_slope_days)
    trend = pd.Series("caution", index=idx)
    trend[(c >= sma) & rising] = "benign"
    trend[c < sma] = "hostile"
    trend[sma.shift(r.trend_slope_days).isna()] = None

    n = r.chop_efficiency_ratio_days
    path = c.diff().abs().rolling(n).sum()
    er = ((c - c.shift(n)).abs() / path).where(path > 0, 0.0)
    chop = pd.Series("caution", index=idx)
    chop[er > r.chop_benign_above] = "benign"
    chop[er < r.chop_hostile_below] = "hostile"
    chop[path.isna()] = None

    def aligned(s: pd.Series) -> pd.Series:
        s = s.dropna()
        last_obs = pd.Series(s.index, index=s.index).reindex(idx, method="ffill")
        vals = s.reindex(idx, method="ffill")
        stale = (idx.to_series() - last_obs).dt.days > max_input_lag_days
        return vals.where(~stale & last_obs.notna())

    v, v3 = aligned(vix), aligned(vix3m)
    ratio = v / v3
    vol = pd.Series("caution", index=idx)
    vol[(ratio < r.vix_term_benign_ratio) & (v < r.vix_caution_level)] = "benign"
    vol[(ratio > r.vix_term_hostile_ratio) | (v > r.vix_hostile_level)] = "hostile"
    vol[ratio.isna()] = None

    cr = credit.dropna()
    cr_sma = cr.rolling(r.credit_sma_days).mean()
    bad = (cr > cr_sma) if r.credit_source == "hy_oas" else (cr < cr_sma)
    cred_lab = pd.Series(np.where(bad, "hostile", "benign"), index=cr.index).where(cr_sma.notna())
    cred = aligned(cred_lab.map({"benign": 0.0, "hostile": 2.0})).map({0.0: "benign", 2.0: "hostile"})

    out = pd.DataFrame({"trend": trend, "chop": chop, "vol": vol, "credit": cred})
    rank = out.apply(lambda col: col.map(RANK))
    worst = rank.max(axis=1)
    regime = worst.map({0: "benign", 1: "caution", 2: "hostile"})
    regime[rank.isna().any(axis=1)] = "unknown"
    out["regime"] = regime
    return out
