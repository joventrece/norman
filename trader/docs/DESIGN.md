# Three-Tier Trading Agent — Design

Priorities, in order: **survive, stay disciplined, then grow.**

The agent drafts, checks and journals trades across three Schwab accounts
(LOW / MEDIUM / HIGH). It **never** places an order without a human tapping
*Approve*, and a deterministic risk engine can veto anything the LLM proposes.

## 1. Architecture

```mermaid
flowchart LR
    subgraph Data["Data layer"]
        MKT[Schwab quotes/chains<br/>Sharadar history]
        MACRO[FRED · EIA · USDA · CFTC COT<br/>NOAA · calendar]
        ALT[EDGAR · arXiv · GitHub · USAspending<br/>patents · jobs · trends]
    end
    subgraph Signals["Signal / discovery layer"]
        REG[Regime model]
        SET[Setup scanners<br/>M1–M4, H1–H3, LOW trend]
        DISC[Theme discovery<br/>≥3 signal families]
    end
    LLM[LLM research agent<br/>drafts thesis tickets<br/>no order access]
    RT[Red-team agent<br/>argues against, scores]
    RISK{{Risk engine<br/>deterministic · veto}}
    APP[Approval service<br/>Telegram · 30-min TTL]
    EXE[Execution adapter<br/>paper simulator / Schwab live<br/>manual futures]
    JRN[(Journal<br/>append-only, hash-chained)]
    REP[Reports · Brier · tax<br/>stress test · dashboards]
    KILL[[Kill switch]]

    Data --> Signals --> LLM --> RT --> RISK
    RISK -- approved --> APP -- human Approve --> RISK2{{Risk re-check<br/>at execution}} --> EXE
    RISK -- rejected --> JRN
    APP -- declined/expired --> JRN
    EXE --> JRN --> REP
    KILL -. cancel all / halt / flatten .-> EXE
```

**Trust boundaries**
- The LLM layer has no broker credentials and no network path to the execution adapter.
- The risk engine runs twice: once before the ticket reaches your phone and again immediately before the order is sent. The second run adds the TTL, price-move, order-window and quote-age checks.
- Fail closed: missing data, an API error, an unparseable config or a missing approval all mean no trade.

## 2. Decisions log (from clarifying questions, 2026-12-15)

| # | Decision |
|---|---|
| Q1 | All three accounts are taxable → full tax-lot, short/long-term and wash-sale tracking. |
| Q2 | HIGH account has options Level 2+ (checked at startup). |
| Q3 | No Schwab API app yet → runbook covers the application; Phase 1 uses free data. |
| Q4 | Paper trading = internal simulator on real Schwab quotes. |
| Q5 | Futures (Phase B) via **manual entry**: agent drafts, you place, you confirm the fill. |
| Q6 | Hosted on a small Linux VPS with Docker Compose. |
| Q7 | Approvals via Telegram, whitelisted chat ID, HMAC-signed buttons. |
| Q8 | Tickets sent only 10:00–11:30 and 15:00–15:45 ET. |
| Q9 | Data: free sources + **Sharadar via Nasdaq Data Link** (survivorship-free, includes delisted). Replaced Norgate, which only runs on Windows. |
| Q10 | Claude API, $50/month hard cap. Hitting the cap pauses drafting, never risk checks. |
| Q11 | Stress test: alert at 20% projected total loss, block risk-adding tickets at 25%. |
| Q12 | Drawdown on unit-value (time-weighted) NAV. Daily loss vs prior close incl. unrealized. |
| Q13 | Rebalance drift = 7 absolute percentage points. |
| Q14 | Phase 3 MEDIUM half size = 0.5% risk/trade, 5% max position. |
| Q15 | SGOV/BIL count toward LOW's 5% cash floor. |
| Q16 | Resting GTC stop-market orders placed right after fill. |
| Q17 | Specific-lot ID, highest cost first. |
| Q18 | All accounts start from cash. |
| A | Halted/killed/review tiers get no contributions or rebalance buys until review clears; rebalancing trims overweight tiers into healthy ones only. |
| B | Theme cap uses full index look-through. |
| E | Kill switch: cancel all + halt; flatten MEDIUM & HIGH now; LOW only after a second confirm showing estimated tax. |
| F | FOMC/CPI/NFP/PCE block all entries for 24h; EIA weekly only energy-tagged, WASDE only ag-tagged; earnings blackout 5 trading days unless the thesis is about earnings. |
| Rules | Tier strategy rules approved as proposed (see §4). |
| Repo | Code lives in `trader/` in this repo. |

## 3. Configuration: one file, tighten-only

All limits live in `config/limits.yaml`. `trader.config` validates it with
strict pydantic models at startup:
- Unknown keys are rejected, so a typo can't silently disable a rule.
- Hard ceilings from the spec are enforced **in code**. For example, MEDIUM `risk_per_trade` must be ≤ 1%, HIGH `drawdown_kill` ≤ 35%, ticket TTL ≤ 30 min, and `allow_market_orders` must be `false`. The YAML can tighten a limit but never loosen it past the spec. Loosening one requires a code change, which shows up in review and the journal.
- `mode: live` is rejected unless `rollout.phase >= 3`.

## 4. Strategy rules (approved)

### Portfolio-wide
- **Regime:** the worst of trend (SPY vs 200-day average), chop (14-day efficiency ratio), volatility (VIX level, VIX/VIX3M) and credit (HYG/IEF vs 100-day average). Size multiplier: benign 1.0, caution 0.5, hostile 0.25. In a hostile regime, no new HIGH longs.
- **Sizing:** shares = floor(min(risk$ × multiplier ÷ (entry − stop), cap ÷ entry)). The math is printed on every ticket.
- **Open-risk caps:** MEDIUM 6% of tier, HIGH 8% of tier, 3% of portfolio per theme.
- **Theme cap:** 25% of the total portfolio per theme, summed across all tiers, with full index look-through. AI tags: ai, semiconductors, power_utilities, datacenter_reit, copper, megacap_index.
- **Discipline:** no adding below cost or at/below the stop, no widening stops, no risk above the last losing trade's risk.
- **Tail hedge:** XSP put debit spreads of about 100 days to expiry, roughly 5% / 15% out of the money. Paid by MEDIUM, at most 1.5% of the portfolio per year (checked quarterly).
- **Stress test:** every Saturday, holdings are re-priced through the 2000–02, 2008, 2020 and 2022 scenarios. Alert at 20%, block at 25%.

### LOW
- **Sleeves:** VTI 20, RSP 10, VXUS 15, IEF 15, SCHZ 10, SCHP 5, GLDM 10, DBMF 10, SGOV 5.
- **Trend filter:** checked on the month-end close. An equity sleeve drops to half weight when it closes more than 1% below its 200-day average, and returns at more than 1% above. Emergency mid-month cut if more than 8% below.
- **Drawdown:** above 10%, no equity buys, de-risk and alert. Full weight returns only with your approval.
- **Sleeve rebalancing:** ±25% relative band, checked quarterly. New cash goes first.
- **Benchmark:** AOR.

### MEDIUM
- **Setups:** M1 trend pullback, M2 base breakout, M3 commodity fundamental, M4 1× inverse hedge (only in a hostile regime).
- **Limits:** 1% risk per trade, 8 positions, 10% per name, 30% per sector, 6% open risk.
- **Drawdown:** risk halves to 0.5% at 10%. Halt and review at 20%.
- **Earnings:** hold only if a 90th-percentile earnings gap costs ≤ 1.5% of the tier.
- **Benchmark:** SPY.

### HIGH (Phase A)
- **Setups:** H1 theme equity (3×ATR stop), H2 defined-risk options, H3 catalyst options.
- **Options rules:** 60–180 days to expiry, open interest ≥ 500, bid/ask spread ≤ 10% of mid, long-option |delta| 0.30–0.60.
- **Limits:** 2% risk per trade, 6 positions, 20% per name, 8% open risk.
- **Daily loss:** 4% stops new orders for the day; the next day runs at half risk.
- **Kill:** 35% drawdown triggers a kill and a 30-day cool-off.
- **Futures:** locked until Phase 5, the tier is ≥ $10k and 6 live months have passed.
- **Benchmark:** QQQ.

## 5. Risk engine

`trader.risk.engine.RiskEngine.check(ticket, state, quote, now, stage)`
returns **all** violated rules as codes. Exits (`reduce` / `close`) are
always allowed, even when a tier is halted or killed, so the engine can never trap a position.

| Code | Rule |
|---|---|
| INCOMPLETE_TICKET, NO_RED_TEAM, UNKNOWN_SETUP | Investment process |
| GLOBAL_KILL, TIER_HALTED, LOW_DERISK, DRAWDOWN_HALT, DRAWDOWN_KILL, DAILY_LOSS_LIMIT, KILL_COOLOFF | Halts |
| ROLLOUT_PHASE, FUTURES_LOCKED | Rollout gates |
| NO_SHORTING, NO_LEVERAGE, INSTRUMENT_NOT_ALLOWED, INVERSE_REGIME, OPTION_* , HOSTILE_REGIME | Instruments |
| BAD_STOP, RISK_PER_TRADE, MAX_OPEN_RISK, MAX_POSITION, MAX_POSITIONS, SECTOR_CAP, INSUFFICIENT_CASH, MIN_CASH | Sizing |
| THEME_CAP, THEME_RISK_CAP, AVERAGING_DOWN, SIZE_UP_AFTER_LOSS, WIDENED_STOP, STRESS_BLOCK, TAIL_HEDGE_BUDGET | Portfolio discipline |
| EVENT_BLACKOUT, EARNINGS_BLACKOUT, CALENDAR_UNKNOWN | Calendar |
| STALE_DATA, MARKET_ORDER, TICKET_EXPIRED, PRICE_MOVED, OUTSIDE_ORDER_WINDOW | Execution |

## 6. Journal and NAV

**Journal** (`trader.journal`): one SQLite table and one row per event. Events include ticket drafted, red-team, risk decision, approval sent / approved / declined / expired, order placed / cancelled / rejected, fill, position closed, outcome, deposit, withdrawal, NAV mark, status change, kill switch, config change, theme flagged and note.
- **Append-only:** triggers abort any UPDATE or DELETE.
- **Hash chain:** each row stores `sha256(prev_hash + contents)`. `verify()` recomputes the chain and reports the first edited, deleted or reordered row.
- **Anchor:** `head()` gives a `(seq, hash)` pair to send off-box daily (Telegram). `verify(anchor=…)` then also catches a full rewrite with recomputed hashes, or a truncation.
- **Declined tickets** stay in the journal with their outcomes, flagged `shadow=True`, so the trades you passed on are scored too.

**NAV** (`trader.nav`): each tier, and the total, is accounted as a unit-value fund.
- Deposits buy units at the pre-deposit unit value, so contributions never move performance or hide a drawdown.
- `NavBook.replay(journal)` rebuilds every ledger from DEPOSIT, WITHDRAWAL and NAV_MARK events, after verifying the chain. The journal is the single source of truth.
- Every NAV update needs the equity of all three tiers, otherwise it fails closed.
- `tier_dollar_limits()` recomputes each tier's dollar limits after every deposit (e.g. MEDIUM risk per trade: $105 → $115 after a $1,000 deposit).

## 7. Data layer

`python -m trader.data refresh` runs nightly; `python -m trader.data status` shows freshness. Sources are configured in `config/data.yaml`, and keys come from environment variables only.

| Dataset | Source | Key | Used for |
|---|---|---|---|
| VIX, VIX3M, HY OAS, Treasury yields, 10y–2y, fed funds, dollar, WTI | FRED public CSV | none | Regime model (vol, term structure, credit, curve) |
| Commitments of Traders, 8 markets (WTI, natgas, gold, silver, copper, corn, soybeans, wheat) | CFTC Socrata, disaggregated | none | M3 positioning percentile |
| Crude, gasoline, distillate stocks; natgas storage | EIA API v2 | `EIA_API_KEY` | M3 inventory vs 5-yr seasonal |
| Daily OHLCV, survivorship-free | Sharadar SEP/SFP (or CSV import) | `NASDAQ_DATA_LINK_API_KEY` | Indicators, LOW trend filter, backtests |
| FOMC dates | federalreserve.gov (parsed) | none | Blackouts |
| CPI, NFP dates | `config/calendar.yaml` (manual, from BLS; FRED lists past dates only) | none | Blackouts |
| PCE dates | BEA page + FRED release calendar (next release only) + manual file | `FRED_API_KEY` | Blackouts |
| EIA weekly report slots | Rule (Wed/Thu 10:30 ET) + manual holiday shifts | none | Energy blackouts |
| WASDE dates | `config/calendar.yaml` (manual) | none | Ag blackouts |

**Fail-closed behaviour**
- Every batch is validated before it's written. Unsorted or duplicate dates, future dates, non-positive prices, impossible OHLC bars, or COT positions larger than open interest all reject the write. Daily moves over 40% are flagged as warnings, since real crashes happen.
- One source failing doesn't stop the others. The failure is logged, and the data simply ages.
- `status()` marks a dataset stale past its age limit (business days for daily data, calendar days for weekly). `require_fresh()` raises `StaleData`, and anything acting on data must call it first.
- **Calendar coverage:** each blackout event type must have known dates at least 35 days ahead. Otherwise the risk engine rejects affected tickets with `CALENDAR_UNKNOWN`. An unknown CPI date blocks everything; unknown WASDE dates block only ag-tagged tickets.
- Fetch errors redact API keys. Requests use the generic default user-agent.

## 8. Regime model and LOW engine

**Regime** (`trader.regime`): a pure function of SPY closes, VIX, VIX3M and credit (HYG/IEF ratio by default, or HY OAS from FRED via `regime.credit_source`). The worst of the four components sets the regime. It raises on missing or stale inputs, so there is no "assume benign". `regime_from_store()` runs `require_fresh()` first. The curve shape (10y–2y) is reported for context only.

**LOW** (`trader.low`):
- **Trend filter:** state per equity sleeve, with the 1% hysteresis band. Evaluated at month-end, with an emergency cut mid-month and no mid-month restores. The first evaluation inside the band starts at reduced weight.
- **Target weights:** freed weight goes to SGOV.
- **Plans:** contribution (buys only, most underweight first), trend change, de-risk (drawdown ≥ 10%), and the quarter-end band check (±25%). All use whole shares, and no non-cash buy may take cash + T-bills under 5%.
- **Tax:** every sell carries an estimated taxable gain.
- **Re-risking:** `clear_derisk()` needs your approval *and* every equity sleeve back on trend.
- **Tickets:** `plan_to_tickets()` emits sells first, then buys. The LOW rule setups (`L_trend_filter`, `L_rebalance`, `L_contribution`, `L_derisk`) are exempt only from probability, timeframe, target and red-team, since they carry no forecast. The config refuses any exemption for non-LOW setups or other fields.
- **Cash sleeve:** SGOV has no sleeve cap in the risk engine, because it absorbs the weight the trend filter frees.

**Tier allocation** (`trader.allocation`): each deposit fills the most underweight healthy tier first. If no tier is underweight, it's split 60/30/10. Halted, killed, review or de-risked tiers are skipped (Proposal A). A full rebalance triggers at more than 7pp drift, only trims into healthy tiers, and always carries a tax-review note.

## 9. MEDIUM and HIGH scanners

`trader.scanners.medium` and `trader.scanners.high` turn price, COT and inventory data into **candidates**. A candidate carries the setup, entry, stop, target, entry trigger, objective invalidation, time limit, exit plan, the signals that fired, and the size with its math. Sizing uses the risk engine's own sizing functions, so a candidate never exceeds what the engine allows.

`Candidate.to_draft_ticket()` leaves thesis, probability, counterargument and red-team blank. The risk engine rejects the draft as `INCOMPLETE_TICKET` until the research and red-team agents fill them in.

- **M1:** trend pullback to the 20-day EMA; RS top 30%; entry on a reclaim of today's high.
- **M2:** 7+ week base, depth ≤ 25%, breakout on ≥ 1.5× volume. Stop is the closer of the base midpoint and 2×ATR, but at least 1.5×ATR.
- **M3:** needs 2 of 4 signals, plus a close above the 50-day average.
  - Signals: curve, commercials at a 3-year extreme (≥ 90th percentile), inventories ≥ 1 SD below the 5-year same-week norm, weather.
  - Curve and weather data aren't wired yet, so they count as "not met". In practice that means COT *and* inventories must both agree.
  - The commodity → ETF map is in `config/universe.yaml`.
- **M4:** 1× inverse only, hostile regime only, and only while the index is below its 200-day average.
- **H1:** the theme must have ≥ 3 signal families and a passed price check; then a close above the 50-day average or a 50-day breakout; 3×ATR stop.
- **H2/H3:** a long option nearest delta 0.45 and about 120 days to expiry, or a debit spread if one option exceeds the budget. Every leg *and* the combined spread must pass the liquidity rules. For H3, the expiry must be at least 7 days after the catalyst.
- **Earnings date:** stocks without a known earnings date are skipped (the engine would reject them anyway).

## 10. Backtester

`python -m trader.backtest [--start] [--end] [--out data/backtest]` runs all three tiers day by day from the local data store. Assumptions are in `config/backtest.yaml`; risk limits come from `limits.yaml` unchanged.

- **No lookahead:** signals use day *t*'s close; orders fill on day *t+1*, at the open or at a stop/trigger inside that day's range. A test changes every price after a date and checks that nothing before it moves.
- **Same rules as live:** every entry, LOW included, goes through the same `RiskEngine`. Rejections are counted by rule code. MEDIUM/HIGH tickets get placeholder thesis and red-team text, because the LLM layer can't be backtested honestly.
- **Execution:** slippage per side is 3 bps for ETFs, 8 for stocks and 5 for inverse ETFs. Commissions are $0, with a 0.3 bp regulatory fee on sells. No margin: a buy is cut to what cash pays for.
  - A MEDIUM/HIGH entry lapses if the next open is more than 1% from the ticket price, mirroring the live expiry rule.
  - M1 is a buy-stop with at most 0.5% chase.
  - LOW rule trades fill at the next open; live, an expired LOW ticket is reissued at the next window.
- **Exits:** a gap through the stop fills at the open; a stop touched intraday fills at the stop. Half the position comes off at the target, then a chandelier trail that only ratchets up. Time limits sell at the next open.
- **Halts and kills:** MEDIUM halts at 20% drawdown and HIGH is killed and flattened at 35%. The backtest can't hold a human review, so they stay off.
- **Contributions:** $35k on day 1, then $1,000 on each month's first trading day. They are routed by the live `allocate_contribution()` and recorded in unit-value ledgers, so deposits never count as returns.
- **Cash:** idle cash earns the last known 3-month T-bill rate minus 15 bp, standing in for SGOV/BIL parking (Q15).
- **Taxes:** sales use highest-cost lots first; realized gains are reported short-term vs long-term, pre-tax.
- **Young ETFs:** they are extended back with proxy returns, scaled to join without a jump:
  - SGOV ← BIL ← T-bills; GLDM ← GLD; VXUS ← VEU ← EFA; SCHZ ← AGG; SCHP ← TIP.
  - DBMF ← T-bills: there is no managed-futures ETF before 2019, which understates that sleeve.
  - The report shows what share of each series is real fund data.
- **Report:** per tier and TOTAL: final equity, contributions vs market gain, CAGR (time-weighted), max drawdown, volatility, Sharpe, worst day.
  - Benchmarks: AOR (LOW), SPY (MEDIUM), QQQ (HIGH).
  - Trade stats per tier and per setup: win rate, average win/loss, expectancy in $ and R, profit factor, and a retire flag for negative expectancy after 30+ trades.
  - Also: costs, T-bill interest, rejection counts, regime share and halt/kill events.
  - Files: `report.md`, `report.json`, `fills.csv`, `trades.csv`, `equity.csv`.
- **Not modeled:** options setups H2/H3 and the XSP tail hedge (no option history), LLM judgment, futures, and taxes. Earnings and macro blackouts apply only if a historical calendar is supplied. Stock setups need Sharadar TICKERS/earnings metadata, which isn't wired in yet; until it is, only ETF setups (LOW, M2 on ETFs, M4) trade.

## 11. Known limits

- **Backtests:** the LLM thesis and discovery layers can't be backtested honestly, because the model already knows what happened. Backtests cover LOW in full, MEDIUM's systematic setups, and HIGH's mechanical rules on a theme list fixed in advance (labeled illustrative). Phase 2 paper trading is the real test of judgment.
- **Small accounts:** the MEDIUM 10% cap usually binds before 1% risk, so real risk per trade is often about 0.5%. HIGH's $70 options budget limits it to narrow spreads.
- **Tail hedge size:** the hedge is small (about one XSP spread per quarter). It's a partial hedge, not full insurance.

## 12. Build plan

1. ✅ Config, domain models, risk engine, violation tests.
2. ✅ Journal (append-only SQLite, hash chain) and unit-value NAV accounting.
3. ✅ Data layer, Phase 1: FRED, CFTC, EIA, Sharadar/CSV prices, macro calendar, freshness checks. (Schwab quotes after API approval; dashboards next.)
4. ✅ Regime model, LOW engine, tier contribution and rebalance planner, MEDIUM (M1–M4) and HIGH (H1–H3) scanners.
5. ✅ Backtester (shares the risk engine; slippage, fees, $1k/month contributions, proxies, T-bill cash). Real results await Sharadar data.
6. LLM research and red-team agents.
7. Telegram approval service, paper simulator, Schwab adapter, kill switch, token-expiry reminder.
8. Reports: monthly per tier, Brier score, theme log, tax and wash-sale tracking.
9. Runbook.
