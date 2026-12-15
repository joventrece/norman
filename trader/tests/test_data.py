"""Data pipeline tests. No network: fixtures are trimmed copies of real responses
(FRED, CFTC, federalreserve.gov, bea.gov captured 2026-12-15) plus synthetic
EIA/Sharadar bodies in their documented formats."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from conftest import NOW, make_ticket, quote
from trader.data.config import load_data_config
from trader.data.http import DataFetchError, MissingKey, make_getter, redact
from trader.data.pipeline import (StaleData, calendar_events, calendar_gaps, refresh,
                                  require_fresh, status)
from trader.data.sources import calendar as cal
from trader.data.sources import cftc, eia, fred
from trader.data.sources.prices import CsvPriceSource, SharadarSource, parse_sharadar
from trader.data.store import Store
from trader.data.validate import validate_cot, validate_prices, validate_series

FX = Path(__file__).parent / "fixtures"
ET = ZoneInfo("America/New_York")
TODAY = date(2026, 12, 15)
NOW_ET = datetime(2026, 12, 15, 7, 0, tzinfo=ET)


def fx(name):
    return (FX / name).read_text()


@pytest.fixture
def cfg():
    return load_data_config()


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def price_frame(n=30, start="2026-10-01", px=100.0):
    d = pd.bdate_range(start, periods=n)
    c = pd.Series([px * (1 + 0.001 * i) for i in range(n)])
    return pd.DataFrame({"date": d, "open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                         "volume": 1e6, "close_adj": c})


# ------------------------------------------------------------ parsers
def test_fred_parse_real_csv():
    df = fred.parse("DGS10", fx("fred_DGS10.csv"))
    assert list(df.columns) == ["date", "value"] and len(df) == 30
    assert df["date"].is_monotonic_increasing and df["value"].dropna().between(0, 20).all()
    assert validate_series("x", df, TODAY).ok


def test_fred_missing_marker_becomes_nan():
    df = fred.parse("DGS10", "observation_date,DGS10\n2026-11-26,.\n2026-11-27,4.1\n")
    assert df["value"].isna().tolist() == [True, False]


def test_fred_schema_change_raises():
    with pytest.raises(DataFetchError):
        fred.parse("DGS10", "when,what\n2026-01-01,1\n")


def test_cftc_parse_real_json():
    df = cftc.parse(fx("cftc.json"))
    assert set(df["market_code"]) == {"067651", "088691"}
    assert df["open_interest"].gt(0).all()
    assert validate_cot(df, TODAY).ok


def test_cftc_schema_change_raises():
    rows = json.loads(fx("cftc.json"))
    for r in rows:
        r.pop("swap__positions_short_all")
    with pytest.raises(DataFetchError, match="schema changed"):
        cftc.parse(json.dumps(rows))


def test_cot_percentile_extremes():
    n = 200
    df = pd.DataFrame({"prod_long": [100.0] * n, "prod_short": [100.0 + i for i in range(n)],
                       "open_interest": [1000.0] * n})
    pct = cftc.net_positioning_percentile(df)
    assert pct.iloc[-1] == 0          # most net-short in the window
    assert pct.iloc[:70].isna().all()


def test_eia_parse_and_error():
    body = {"response": {"data": [
        {"period": "2026-12-05", "series": "WCESTUS1", "value": "421000"},
        {"period": "2026-11-28", "series": "WCESTUS1", "value": "425000"}]}}
    df = eia.parse("WCESTUS1", json.dumps(body))
    assert df["date"].is_monotonic_increasing and df["value"].iloc[-1] == 421000
    with pytest.raises(DataFetchError):
        eia.parse("WCESTUS1", json.dumps({"error": {"code": "API_KEY_MISSING"}}))


def test_sharadar_parse_and_pagination():
    cols = [{"name": c} for c in ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj"]]
    page1 = {"datatable": {"data": [["SPY", "2026-12-10", 600, 605, 598, 603, 1e7, 603]], "columns": cols},
             "meta": {"next_cursor_id": "abc"}}
    page2 = {"datatable": {"data": [["SPY", "2026-12-11", 603, 607, 601, 606, 1e7, 606]], "columns": cols},
             "meta": {"next_cursor_id": None}}
    calls = []

    def get(url, params=None):
        calls.append(params.get("qopts.cursor_id"))
        return json.dumps(page1 if "qopts.cursor_id" not in params else page2)

    import os
    os.environ["NASDAQ_DATA_LINK_API_KEY"] = "test-key"
    try:
        df = SharadarSource(get).history("SPY", "2026-01-01")
    finally:
        del os.environ["NASDAQ_DATA_LINK_API_KEY"]
    assert calls == [None, "abc"] and len(df) == 2 and df["close_adj"].iloc[-1] == 606


def test_sharadar_falls_back_to_sfp_for_etfs():
    cols = [{"name": c} for c in ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj"]]
    empty = {"datatable": {"data": [], "columns": cols}, "meta": {}}
    full = {"datatable": {"data": [["GLDM", "2026-12-11", 50, 51, 49, 50.5, 1e6, 50.5]], "columns": cols}, "meta": {}}
    get = lambda url, params=None: json.dumps(full if "/SFP." in url else empty)
    import os
    os.environ["NASDAQ_DATA_LINK_API_KEY"] = "k"
    try:
        assert len(SharadarSource(get).history("GLDM", "2026-01-01")) == 1
    finally:
        del os.environ["NASDAQ_DATA_LINK_API_KEY"]


def test_sharadar_error_and_missing_key(monkeypatch):
    with pytest.raises(DataFetchError):
        parse_sharadar(json.dumps({"quandl_error": {"code": "QEPx04", "message": "bad key"}}))
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    with pytest.raises(MissingKey):
        SharadarSource(lambda *a, **k: "").history("SPY", "2026-01-01")


def test_csv_price_source(tmp_path):
    price_frame().drop(columns=["close_adj"]).to_csv(tmp_path / "SPY.csv", index=False)
    df = CsvPriceSource(tmp_path).history("SPY", "2026-10-15")
    assert df["date"].min() >= pd.Timestamp("2026-10-15") and (df["close_adj"] == df["close"]).all()


# ------------------------------------------------------------ validation
def test_price_validation_catches_bad_bars():
    good = price_frame()
    assert validate_prices("X", good, TODAY).ok
    for mutate, msg in [
        (lambda d: d.assign(high=d["low"] * 0.5), "high below"),
        (lambda d: d.assign(close=-1.0), "non-positive"),
        (lambda d: pd.concat([d, d.iloc[[-1]]]), "duplicate"),
        (lambda d: d.iloc[::-1], "not sorted"),
        (lambda d: d.assign(date=d["date"] + pd.Timedelta(days=400)), "future"),
        (lambda d: d.assign(volume=-5), "negative volume"),
    ]:
        rep = validate_prices("X", mutate(good.copy()), TODAY)
        assert not rep.ok and any(msg in e for e in rep.errors), (msg, rep.errors)


def test_big_move_is_warning_not_error():
    d = price_frame()
    d.loc[10:, ["open", "high", "low", "close", "close_adj"]] *= 0.5
    rep = validate_prices("X", d, TODAY)
    assert rep.ok and rep.warnings


def test_cot_position_over_open_interest_rejected():
    df = cftc.parse(fx("cftc.json"))
    df.loc[0, "mm_long"] = df.loc[0, "open_interest"] * 2
    assert not validate_cot(df, TODAY).ok


# ------------------------------------------------------------ calendar
def test_fomc_parse_real_page():
    ev = cal.parse_fomc(fx("fomc.html"))
    dates = [e[1].date().isoformat() for e in ev]
    assert "2026-12-09" in dates and "2027-01-27" in dates and "2027-11-17" in dates
    assert all(e[1].hour == 14 and e[1].tzinfo is not None for e in ev)


def test_fomc_cross_month_and_unscheduled():
    html = ('<h4><a id="1">2027 FOMC Meetings</a></h4>'
            '<div class="fomc-meeting__month x"><strong>Apr/May</strong></div>'
            '<div class="fomc-meeting__date x">30-1</div>'
            '<div class="fomc-meeting__month x"><strong>August</strong></div>'
            '<div class="fomc-meeting__date x">15 (unscheduled)</div>')
    ev = cal.parse_fomc(html)
    assert [e[1].date() for e in ev] == [date(2027, 5, 1)]


def test_fomc_layout_change_raises():
    with pytest.raises(DataFetchError):
        cal.parse_fomc("<html>new layout</html>")


def test_bea_pce_real_page():
    ev = cal.parse_bea_pce(fx("bea.html"), TODAY)
    assert ("PCE", datetime(2026, 12, 23, 8, 30, tzinfo=ET)) in ev


def test_bea_year_rollover():
    html = ('<div class="release-date">January 30</div> <td class="release-title x">'
            'Personal Income and Outlays, December 2026</td>')
    assert cal.parse_bea_pce(html, TODAY)[0][1].year == 2027


def test_fred_release_parse():
    body = json.dumps({"release_dates": [{"release_id": 10, "date": "2027-01-13"}]})
    assert cal.parse_fred_release("CPI", body, "08:30") == [("CPI", datetime(2027, 1, 13, 8, 30, tzinfo=ET))]


def test_eia_weekly_rule():
    ev = cal.eia_weekly("EIA_PETROLEUM_WEEKLY", 2, "10:30", TODAY, 21)
    assert all(e[1].weekday() == 2 and e[1].hour == 10 for e in ev) and len(ev) == 3


def test_manual_events_and_cancellations(tmp_path):
    p = tmp_path / "cal.yaml"
    p.write_text("events:\n  - {name: WASDE, at: '2027-01-12 12:00'}\n"
                 "cancel:\n  - {name: EIA_PETROLEUM_WEEKLY, at: '2026-12-16 10:30'}\n")
    add, cancel = cal.load_manual(p)
    rule = cal.eia_weekly("EIA_PETROLEUM_WEEKLY", 2, "10:30", TODAY, 14)
    merged = cal.merge(rule, add, cancel=cancel)
    assert ("WASDE", datetime(2027, 1, 12, 12, 0, tzinfo=ET)) in merged
    assert ("EIA_PETROLEUM_WEEKLY", datetime(2026, 12, 16, 10, 30, tzinfo=ET)) not in merged


def test_coverage_gaps():
    ev = [("FOMC", NOW_ET + timedelta(days=100)), ("CPI", NOW_ET + timedelta(days=10))]
    assert cal.coverage_gaps(ev, ["FOMC", "CPI", "WASDE"], NOW_ET, 35) == ["CPI", "WASDE"]


# ------------------------------------------------------------ calendar gaps -> risk engine
def test_unknown_global_calendar_blocks_everything(engine, state):
    s = state.model_copy(update={"calendar_gaps": ["CPI"]})
    d = engine.check(make_ticket(), s, quote(), NOW)
    assert not d.approved and "CALENDAR_UNKNOWN" in d.codes


def test_unknown_tagged_calendar_blocks_only_tagged(engine, state):
    s = state.model_copy(update={"calendar_gaps": ["WASDE"]})
    assert engine.check(make_ticket(), s, quote(), NOW).approved
    ag = make_ticket(themes=["agriculture"], sector="Agriculture")
    assert "CALENDAR_UNKNOWN" in engine.check(ag, s, quote(), NOW).codes


# ------------------------------------------------------------ pipeline
def fake_get(routes: dict[str, str]):
    def get(url, params=None):
        for key, body in routes.items():
            if key in url and (params is None or "id" not in params or params["id"] in body.split("\n")[0]):
                return body
        raise DataFetchError(f"no route for {url}")
    return get


def test_refresh_writes_validated_data_and_logs(store, cfg, monkeypatch, tmp_path):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    get = fake_get({"fredgraph": fx("fred_DGS10.csv"), "publicreporting": fx("cftc.json"),
                    "fomccalendars": fx("fomc.html"), "bea.gov": fx("bea.html")})
    for s in cfg.prices.core:
        price_frame(start="2026-11-02").to_csv(tmp_path / f"{s}.csv", index=False)
    res = {r.dataset: r for r in refresh(store, cfg, get, NOW_ET, price_source=CsvPriceSource(tmp_path))}
    assert res["fred:DGS10"].status == "ok" and res["fred:DGS10"].rows == 30
    assert res["fred:VIXCLS"].status == "error"        # fake router has no VIX body: logged, others continue
    assert res["cftc"].status == "warn" and "no rows for" in res["cftc"].message   # only 2 of 8 markets
    assert res["eia:WCESTUS1"].status == "skipped" and "EIA_API_KEY" in res["eia:WCESTUS1"].message
    assert res["calendar:CPI"].status == "skipped"
    assert res["calendar:fomc"].status == "ok" and res["prices:SPY"].status == "ok"
    assert len(store.series("fred", "DGS10")) == 30
    assert store.last_fetch("fred:VIXCLS")[1] == "error"


def test_invalid_data_is_not_written(store, cfg):
    bad = "observation_date,DGS10\n2026-12-02,4.1\n2026-12-01,4.0\n"    # unsorted
    res = refresh(store, cfg, lambda url, params=None: bad, NOW_ET, only={"fred"})
    assert all(r.status == "error" for r in res)
    assert store.series("fred", "DGS10").empty


def test_status_staleness_and_require_fresh(store, cfg):
    df = fred.parse("VIXCLS", "observation_date,VIXCLS\n2026-12-08,20\n2026-12-11,21\n")
    store.upsert_series("fred", "VIXCLS", df)
    st = {s.dataset: s for s in status(store, cfg, NOW_ET)}
    assert st["fred:VIXCLS"].age == 2 and not st["fred:VIXCLS"].stale   # Fri -> Tue = 2 business days
    assert st["fred:DGS10"].stale and st["fred:DGS10"].last_date is None
    require_fresh(store, cfg, NOW_ET, ["fred:VIXCLS"])
    with pytest.raises(StaleData, match="DGS10"):
        require_fresh(store, cfg, NOW_ET, ["fred:VIXCLS", "fred:DGS10"])
    later = NOW_ET + timedelta(days=7)
    with pytest.raises(StaleData):
        require_fresh(store, cfg, later, ["fred:VIXCLS"])


def test_cftc_stale_if_any_market_missing(store, cfg):
    store.upsert_cot(cftc.parse(fx("cftc.json")))     # only 2 of 8 markets
    st = {s.dataset: s for s in status(store, cfg, NOW_ET)}
    assert st["cftc"].stale


def test_calendar_gaps_from_store(store, cfg, limits):
    store.replace_events("fed", cal.parse_fomc(fx("fomc.html")))
    store.replace_events("rule", [e for n, wd in cfg.calendar.eia_weekly.items()
                                  for e in cal.eia_weekly(n, wd, "10:30", TODAY, 400)])
    gaps = calendar_gaps(store, cfg, limits, NOW_ET)
    assert "FOMC" not in gaps and "EIA_PETROLEUM_WEEKLY" not in gaps
    assert {"CPI", "NFP", "PCE", "WASDE"} <= set(gaps)
    store.replace_events("manual_cancel", [("FOMC", datetime(2027, 1, 27, 14, 0, tzinfo=ET))])
    assert ("FOMC", datetime(2027, 1, 27, 14, 0, tzinfo=ET)) not in calendar_events(store)


# ------------------------------------------------------------ http
def test_redact_hides_keys():
    assert "secret" not in redact("GET https://x/?api_key=secret&a=1 failed")


def test_getter_retries_5xx_not_4xx(monkeypatch):
    import requests
    calls = []

    class R:
        def __init__(self, code): self.status_code, self.text = code, "x"

    seq = iter([R(503), R(503), R(200)])
    monkeypatch.setattr(requests.Session, "get", lambda self, url, params=None, timeout=None: (calls.append(1), next(seq))[1])
    assert make_getter(sleep=lambda s: None)("https://x") == "x" and len(calls) == 3
    calls.clear()
    monkeypatch.setattr(requests.Session, "get", lambda self, url, params=None, timeout=None: (calls.append(1), R(403))[1])
    with pytest.raises(DataFetchError, match="403"):
        make_getter(sleep=lambda s: None)("https://x/?api_key=s3cret")
    assert len(calls) == 1
