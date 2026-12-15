# trader — three-tier, human-approved trading agent

Status: **Phase 1 build (no trading).** See `docs/DESIGN.md`.

- `config/limits.yaml` — every risk limit, in one file (tighten-only; validated at startup)
- `src/trader/config.py` — strict config schema
- `src/trader/risk/` — deterministic risk engine and sizing
- `tests/` — tests that try to break every risk rule

```bash
cd trader
pip install -e ".[dev]"
pytest -q
```
