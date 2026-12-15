"""python -m trader.backtest [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--out DIR]

Runs the full three-tier backtest on the local data store (fill it first with
`python -m trader.data refresh`). Writes report.md, report.json, fills.csv,
trades.csv and equity.csv to --out.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd

from trader.backtest.engine import Backtester, load_bt_config
from trader.backtest.metrics import report, to_markdown
from trader.backtest.proxies import build, coverage
from trader.config import load_limits
from trader.data.config import load_data_config
from trader.data.store import Store
from trader.scanners.common import SymbolInfo, load_universe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="trader.backtest")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--out", default="data/backtest")
    args = ap.parse_args(argv)

    limits, uni, bt = load_limits(), load_universe(), load_bt_config()
    dcfg = load_data_config()
    store = Store(dcfg.path(dcfg.store_path))
    symbols = sorted(set(dcfg.prices.core) | set(dcfg.prices.backtest_proxies))
    raw = {s: df for s in symbols if not (df := store.prices(s)).empty}
    if limits.regime.index_symbol not in raw:
        print(f"No price history for {limits.regime.index_symbol}. Connect Sharadar (docs/KEYS.md) "
              "and run `python -m trader.data refresh --only prices` first.")
        return 2
    vix, vix3m = store.series("fred", "VIXCLS"), store.series("fred", "VXVCLS")
    dgs3mo = store.series("fred", "DGS3MO")
    cal = raw[limits.regime.index_symbol].index
    prices, prov = build(raw, bt.proxies, dgs3mo if len(dgs3mo) else None, cal)

    etfs = set(dcfg.prices.core) | set(dcfg.prices.backtest_proxies)
    inverse = set(uni.index_hedges)

    def infos(sym: str, d: date) -> SymbolInfo | None:
        if sym in inverse:
            return SymbolInfo(sym, "inverse_etf")
        if sym in etfs:
            return SymbolInfo(sym, "etf")
        return None                      # stocks need Sharadar TICKERS metadata (not wired yet)

    credit = None
    if limits.regime.credit_source == "hy_oas":
        credit = store.series("fred", "BAMLH0A0HYM2")
    eng = Backtester(limits, uni, bt, prices, infos, vix, vix3m, credit,
                     tbill_yield=dgs3mo if len(dgs3mo) else None)
    res = eng.run(date.fromisoformat(args.start) if args.start else None,
                  date.fromisoformat(args.end) if args.end else None)

    for s in prov:
        share = coverage(prices[s], raw.get(s), res.dates[0], res.dates[-1])
        prov[s] += f"; {share:.0%} of the test period is real fund data"
    rep = report(res, prices, limits.journal.retire_strategy_min_trades, prov)
    rep["not_modeled"].append("Individual stocks: no Sharadar TICKERS/earnings metadata wired in, so stock "
                              "setups don't trade in this run")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(to_markdown(rep))
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    pd.DataFrame([asdict(f) for f in res.fills]).to_csv(out / "fills.csv", index=False)
    pd.DataFrame([asdict(t) for t in res.trades]).to_csv(out / "trades.csv", index=False)
    pd.DataFrame(res.equity, index=pd.DatetimeIndex(res.dates)).to_csv(out / "equity.csv")
    print(to_markdown(rep))
    print(f"\nWritten to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
