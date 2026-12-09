"""Local storage so analysed offers and payslip results survive an app restart.

One SQLite file (data/offerlens.db by default, git-ignored). SQLite is part of Python, so
there is no server to run. Each saved item is a row holding the result as JSON - the same
Pydantic models the app already uses, so saving is model_dump_json() and loading is
model_validate_json().

What's stored: the extracted salary, terms, clause findings (with their short quotes) and
payslip figures. NOT stored: the original PDFs or their full text. Everything stays on this
computer.

If a saved row can't be read any more (e.g. after a code change renamed a field in a way the
defaults can't cover), it's skipped with a warning instead of crashing the app.
"""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    kind       TEXT NOT NULL,   -- 'offer' or 'payslip'
    name       TEXT NOT NULL,   -- what the user sees, e.g. the company name
    data       TEXT NOT NULL,   -- the result as JSON
    saved_at   TEXT NOT NULL,
    PRIMARY KEY (kind, name)
)
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # A short-lived connection per call: the web API serves requests on different threads.
        return sqlite3.connect(self.path)

    def save(self, kind: str, name: str, item: BaseModel) -> None:
        """Insert or replace (saving the same name again keeps only the latest)."""
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO items (kind, name, data, saved_at) VALUES (?, ?, ?, ?)",
                (kind, name, item.model_dump_json(), datetime.now().isoformat(timespec="seconds")),
            )

    def load_all(self, kind: str, model: type[BaseModel]) -> dict[str, BaseModel]:
        """Everything of one kind, oldest first. Unreadable rows are skipped, not fatal."""
        out: dict[str, BaseModel] = {}
        with self._connect() as db:
            rows = db.execute(
                "SELECT name, data FROM items WHERE kind = ? ORDER BY saved_at", (kind,)
            ).fetchall()
        for name, data in rows:
            try:
                out[name] = model.model_validate_json(data)
            except (ValidationError, json.JSONDecodeError) as e:
                log.warning("Skipping saved %s %r: it no longer matches the app (%s)",
                            kind, name, type(e).__name__)
        return out

    def saved_at(self, kind: str) -> dict[str, str]:
        with self._connect() as db:
            return dict(db.execute(
                "SELECT name, saved_at FROM items WHERE kind = ?", (kind,)).fetchall())

    def delete(self, kind: str, name: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM items WHERE kind = ? AND name = ?", (kind, name))
