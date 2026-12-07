"""Saved analyses survive restarts; bad rows never crash the app."""

import sqlite3

from test_compare import NIMBUS, QUILL, analysis

from offerlens.agents.offer import OfferAnalysis
from offerlens.store import Store


def test_saved_offers_come_back_after_a_restart(tmp_path):
    db = tmp_path / "offerlens.db"
    Store(db).save("offer", NIMBUS, analysis(NIMBUS, red=2))
    Store(db).save("offer", QUILL, analysis(QUILL))
    loaded = Store(db).load_all("offer", OfferAnalysis)  # a brand-new Store = an app restart
    assert list(loaded) == [NIMBUS, QUILL]
    assert loaded[NIMBUS].ctc.ctc.stated_ctc == 1_800_000
    assert [f.title for f in loaded[NIMBUS].findings] == ["red 0", "red 1"]


def test_saving_the_same_name_keeps_only_the_latest(tmp_path):
    s = Store(tmp_path / "x.db")
    s.save("offer", NIMBUS, analysis(NIMBUS, red=1))
    s.save("offer", NIMBUS, analysis(NIMBUS, red=3))
    assert len(s.load_all("offer", OfferAnalysis)[NIMBUS].findings) == 3


def test_kinds_are_separate_and_delete_works(tmp_path):
    s = Store(tmp_path / "x.db")
    s.save("offer", NIMBUS, analysis(NIMBUS))
    assert s.load_all("payslip", OfferAnalysis) == {}
    s.delete("offer", NIMBUS)
    assert s.load_all("offer", OfferAnalysis) == {}


def test_unreadable_row_is_skipped_not_fatal(tmp_path, caplog):
    db = tmp_path / "x.db"
    s = Store(db)
    s.save("offer", QUILL, analysis(QUILL))
    with sqlite3.connect(db) as con:  # e.g. saved by an older, incompatible version
        con.execute("INSERT INTO items VALUES ('offer', 'Broken', '{\"nope\": 1}', '2026')")
    loaded = s.load_all("offer", OfferAnalysis)
    assert list(loaded) == [QUILL] and "Broken" in caplog.text
