# trader — three-tier, human-approved trading agent

Status: **Phase 1 build (no trading).** See `docs/DESIGN.md`.

- `config/limits.yaml` — every risk limit, in one file (tighten-only; validated at startup)
- `src/trader/config.py` — strict config schema
- `src/trader/risk/` — deterministic risk engine and sizing
- `src/trader/data/` — data pipelines (`python -m trader.data refresh|status`)
- `src/trader/regime.py`, `low.py`, `allocation.py`, `scanners/` — regime model, LOW engine, MEDIUM/HIGH scanners
- `src/trader/backtest/` — backtester (`python -m trader.backtest --start 2005-01-03`); assumptions in `config/backtest.yaml`
- `tests/` — tests that try to break every risk rule

```bash
cd trader
pip install -e ".[dev]"
pytest -q
```
