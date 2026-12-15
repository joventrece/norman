from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest
from hypothesis import given, settings, strategies as st

from conftest import NOW, make_ticket, quote
from trader.config import TierName
from trader.journal import EventKind, Journal, JournalCorrupted
from trader.nav import TOTAL, NavBook, UnitLedger, tier_dollar_limits

EQ0 = {"LOW": 0.0, "MEDIUM": 0.0, "HIGH": 0.0}


@pytest.fixture
def journal(tmp_path):
    j = Journal(tmp_path / "journal.sqlite")
    yield j
    j.close()


def raw(journal):
    """A second connection with the guard triggers dropped: simulates someone editing the file."""
    db = sqlite3.connect(journal.path, isolation_level=None)
    db.execute("DROP TRIGGER events_no_update")
    db.execute("DROP TRIGGER events_no_delete")
    return db


# ------------------------------------------------------------ journal
def test_append_and_verify(journal):
    for i in range(5):
        journal.append(EventKind.NOTE, {"i": i}, ts=NOW + timedelta(seconds=i))
    assert journal.verify() == 5
    evs = list(journal.events())
    assert [e.seq for e in evs] == [1, 2, 3, 4, 5]
    assert all(evs[i].prev_hash == evs[i - 1].hash for i in range(1, 5))


def test_update_and_delete_are_blocked(journal):
    journal.append(EventKind.NOTE, {"x": 1}, ts=NOW)
    with sqlite3.connect(journal.path) as db:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            db.execute("UPDATE events SET payload='{}'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            db.execute("DELETE FROM events")


def test_edited_payload_detected_even_without_triggers(journal):
    for i in range(3):
        journal.append(EventKind.NOTE, {"i": i}, ts=NOW)
    raw(journal).execute("""UPDATE events SET payload='{"i":99}' WHERE seq=2""")
    with pytest.raises(JournalCorrupted) as e:
        journal.verify()
    assert e.value.seq == 2


def test_deleted_row_detected(journal):
    for i in range(3):
        journal.append(EventKind.NOTE, {"i": i}, ts=NOW)
    raw(journal).execute("DELETE FROM events WHERE seq=2")
    with pytest.raises(JournalCorrupted, match="missing row"):
        journal.verify()


def test_rehashed_rewrite_detected_by_anchor(journal):
    """Someone rewrites a row AND recomputes every hash after it: only the anchor catches it."""
    from trader.journal import _row_hash
    for i in range(3):
        journal.append(EventKind.NOTE, {"i": i}, ts=NOW)
    anchor = journal.head()
    db = raw(journal)
    rows = db.execute("SELECT * FROM events ORDER BY seq").fetchall()
    prev = "0" * 64
    for seq, ts, kind, tid, tier, payload, _, _ in rows:
        payload = '{"i":42}' if seq == 1 else payload
        h = _row_hash(prev, seq, ts, kind, tid, tier, payload)
        db.execute("UPDATE events SET payload=?, prev_hash=?, hash=? WHERE seq=?", (payload, prev, h, seq))
        prev = h
    journal.verify()                       # internally consistent...
    with pytest.raises(JournalCorrupted, match="anchor"):
        journal.verify(anchor=anchor)       # ...but doesn't match the exported head


def test_truncation_detected_by_anchor(journal):
    for i in range(3):
        journal.append(EventKind.NOTE, {"i": i}, ts=NOW)
    anchor = journal.head()
    raw(journal).execute("DELETE FROM events WHERE seq=3")
    with pytest.raises(JournalCorrupted, match="shorter"):
        journal.verify(anchor=anchor)


def test_unknown_kind_and_naive_time_rejected(journal):
    with pytest.raises(ValueError):
        journal.append("made_up_kind", {}, ts=NOW)
    with pytest.raises(ValueError):
        journal.append(EventKind.NOTE, {}, ts=NOW.replace(tzinfo=None))


def test_chain_continues_after_reopen(tmp_path):
    p = tmp_path / "j.sqlite"
    j = Journal(p); j.append(EventKind.NOTE, {"a": 1}, ts=NOW); j.close()
    j = Journal(p); e = j.append(EventKind.NOTE, {"a": 2}, ts=NOW)
    assert e.seq == 2 and j.verify() == 2
    j.close()


def test_full_ticket_lifecycle_including_declined(journal, engine, state):
    t = make_ticket(id="T-42")
    journal.record_ticket(t)
    d = engine.check(t, state, quote(), NOW)
    journal.record_risk_decision(t, d, "proposal", ts=NOW)
    journal.append(EventKind.APPROVAL_SENT, {"chat": "owner"}, ticket_id=t.id, tier=t.tier, ts=NOW)
    journal.append(EventKind.DECLINED, {"reason": "don't like the chart"}, ticket_id=t.id, tier=t.tier, ts=NOW)
    journal.record_outcome(t.id, "MEDIUM", probability=0.6, happened=True, ts=NOW, shadow=True)
    kinds = [e.kind for e in journal.lifecycle("T-42")]
    assert kinds == [EventKind.TICKET_DRAFTED, EventKind.RISK_DECISION, EventKind.APPROVAL_SENT,
                     EventKind.DECLINED, EventKind.OUTCOME]
    drafted = journal.lifecycle("T-42")[0].payload
    assert drafted["thesis"] == t.thesis and drafted["probability"] == 0.6
    assert journal.verify() == 5


def test_rejected_ticket_records_every_violation(journal, engine, state):
    t = make_ticket(id="T-bad", side="sell_short", red_team=None)
    d = engine.check(t, state, quote(), NOW)
    ev = journal.record_risk_decision(t, d, "proposal", ts=NOW)
    codes = {v["code"] for v in ev.payload["violations"]}
    assert {"NO_SHORTING", "NO_RED_TEAM"} <= codes and ev.payload["approved"] is False


def test_outcome_probability_validated(journal):
    with pytest.raises(ValueError):
        journal.record_outcome("T", "HIGH", probability=1.0, happened=True, ts=NOW)


# ------------------------------------------------------------ NAV
def test_deposit_does_not_change_unit_value():
    led = UnitLedger("X")
    led.deposit(10000, 0, NOW)
    led.mark(11000, NOW)                      # +10%
    led.deposit(1000, 11000, NOW)
    assert led.unit_value == pytest.approx(1.10)
    assert led.equity == 12000 and led.contributions == 11000
    assert led.market_gain == pytest.approx(1000)


def test_deposit_cannot_hide_drawdown():
    """The Q12 example: a raw balance would show 0% drawdown here."""
    led = UnitLedger("MEDIUM")
    led.deposit(10000, 0, NOW)
    led.mark(9000, NOW)                       # -10%
    led.deposit(1000, 9000, NOW)              # balance back to 10,000
    assert led.equity == 10000
    assert led.drawdown == pytest.approx(0.10)


def test_daily_loss_vs_prior_close():
    led = UnitLedger("HIGH")
    led.deposit(3500, 0, NOW)
    led.mark(3600, NOW, close=True)
    led.mark(3420, NOW + timedelta(hours=20))
    assert led.daily_loss == pytest.approx(0.05)
    assert led.drawdown == pytest.approx(0.05)


def test_withdrawal_and_bounds():
    led = UnitLedger("LOW")
    led.deposit(1000, 0, NOW)
    led.mark(1200, NOW)
    led.withdraw(600, 1200, NOW)
    assert led.unit_value == pytest.approx(1.2) and led.equity == 600
    with pytest.raises(ValueError):
        led.withdraw(700, 600, NOW)
    with pytest.raises(ValueError):
        led.deposit(-5, 600, NOW)
    with pytest.raises(ValueError):
        led.mark(-1, NOW)


def test_wiped_out_tier_cannot_take_deposit():
    led = UnitLedger("HIGH")
    led.deposit(3500, 0, NOW)
    led.mark(0, NOW)
    assert led.drawdown == 1.0
    with pytest.raises(ValueError, match="review"):
        led.deposit(100, 0, NOW)


def seed_book(journal=None):
    book = NavBook(journal)
    eq = dict(EQ0)
    for tier, amt in (("LOW", 21000), ("MEDIUM", 10500), ("HIGH", 3500)):
        book.deposit(tier, amt, eq, NOW)
        eq[tier] = amt
    return book


def test_book_total_ledger_and_tier_state(engine):
    book = seed_book()
    assert book[TOTAL].equity == 35000
    book.mark({"LOW": 21000, "MEDIUM": 9450, "HIGH": 3500}, NOW, close=True)
    assert book["MEDIUM"].drawdown == pytest.approx(0.10)
    assert book[TOTAL].drawdown == pytest.approx(1050 / 35000)
    f = book["MEDIUM"].tier_state_fields()
    assert f["equity"] == 9450 and f["unit_value"] == pytest.approx(0.9)


def test_book_requires_every_tier_equity():
    book = seed_book()
    with pytest.raises(ValueError, match="fail closed"):
        book.mark({"LOW": 21000, "MEDIUM": 10500}, NOW)


def test_replay_from_journal_matches_live_book(journal):
    book = seed_book(journal)
    book.mark({"LOW": 21500, "MEDIUM": 10000, "HIGH": 3800}, NOW + timedelta(days=1), close=True)
    book.deposit("MEDIUM", 1000, {"LOW": 21500, "MEDIUM": 10000, "HIGH": 3800}, NOW + timedelta(days=2))
    book.mark({"LOW": 21400, "MEDIUM": 11100, "HIGH": 3700}, NOW + timedelta(days=3))
    again = NavBook.replay(journal)
    for k in ("LOW", "MEDIUM", "HIGH", TOTAL):
        a, b = book[k], again[k]
        assert (a.units, a.unit_value, a.peak_unit_value, a.prior_close_unit_value, a.contributions, a.equity) == \
               pytest.approx((b.units, b.unit_value, b.peak_unit_value, b.prior_close_unit_value, b.contributions, b.equity))


def test_replay_refuses_tampered_journal(journal):
    seed_book(journal)
    raw(journal).execute("""UPDATE events SET payload=replace(payload,'10500','20500') WHERE seq=2""")
    with pytest.raises(JournalCorrupted):
        NavBook.replay(journal)


@settings(max_examples=200, deadline=None)
@given(deposits=st.lists(st.floats(1, 5000), min_size=1, max_size=20), r=st.floats(-0.5, 1.0))
def test_unit_value_moves_only_with_returns(deposits, r):
    """Any deposit schedule at flat prices leaves unit value at 1.0; one return r moves it to 1+r."""
    led = UnitLedger("X")
    eq = 0.0
    for d in deposits:
        led.deposit(d, eq, NOW)
        eq += d
    assert led.unit_value == pytest.approx(1.0)
    led.mark(eq * (1 + r), NOW)
    assert led.unit_value == pytest.approx(1 + r)
    assert led.contributions == pytest.approx(sum(deposits))


# ------------------------------------------------------------ dollar limits
def test_dollar_limits_today(limits):
    m = tier_dollar_limits(limits, TierName.MEDIUM, 10500)
    assert m["risk_per_trade"] == pytest.approx(105) and m["max_position"] == pytest.approx(1050)
    h = tier_dollar_limits(limits, TierName.HIGH, 3500)
    assert h["risk_per_trade"] == pytest.approx(70) and h["daily_loss_limit"] == pytest.approx(140)
    low = tier_dollar_limits(limits, TierName.LOW, 21000)
    assert low["min_cash"] == pytest.approx(1050) and low["sleeve_VTI"] == pytest.approx(4200)


def test_dollar_limits_recalculate_after_deposit(limits):
    book = seed_book()
    book.deposit("MEDIUM", 1000, {"LOW": 21000, "MEDIUM": 10500, "HIGH": 3500}, NOW)
    m = tier_dollar_limits(limits, "MEDIUM", book["MEDIUM"].equity)
    assert m["risk_per_trade"] == pytest.approx(115)


def test_phase3_half_size_dollar_limits(limits):
    m = tier_dollar_limits(limits, "MEDIUM", 10500, rollout_phase=3)
    assert m["risk_per_trade"] == pytest.approx(52.5) and m["max_position"] == pytest.approx(525)
