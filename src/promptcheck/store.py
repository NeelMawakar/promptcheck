"""SQLite storage: runs, per-job results and a response cache.

The cache is keyed by `request_fingerprint` (model, system, prompt, params and
sample number), so any change to the request misses. Only successful responses
are cached. Everything is synchronous: SQLite calls take microseconds next to a
model call, so running them on the event loop thread keeps the code simple and
avoids cross-thread connection rules.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .graders import JobGrade
from .providers import Provider, Request, Response, request_fingerprint
from .runner import RunConfig, RunResult

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY,
  suite TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt TEXT NOT NULL,
  config TEXT NOT NULL,
  started_at REAL NOT NULL,
  finished_at REAL
);
CREATE TABLE IF NOT EXISTS results (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  case_id TEXT NOT NULL,
  repeat INTEGER NOT NULL,
  output TEXT,
  error TEXT,
  attempts INTEGER NOT NULL,
  seconds REAL NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  cost_usd REAL,
  cached INTEGER NOT NULL,
  PRIMARY KEY (run_id, case_id, repeat)
);
CREATE TABLE IF NOT EXISTS grades (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  case_id TEXT NOT NULL,
  repeat INTEGER NOT NULL,
  idx INTEGER NOT NULL,
  type TEXT NOT NULL,
  passed INTEGER NOT NULL,
  detail TEXT NOT NULL,
  PRIMARY KEY (run_id, case_id, repeat, idx)
);
CREATE TABLE IF NOT EXISTS cache (
  key TEXT PRIMARY KEY,
  model TEXT NOT NULL,
  text TEXT NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  created_at REAL NOT NULL
);
"""


@dataclass(frozen=True)
class Pricing:
    """Dollars per million tokens. Prices are supplied by the user: promptcheck
    ships none, because they change and a stale table would be a false claim."""
    input_per_m: float = 0.0
    output_per_m: float = 0.0

    def __post_init__(self) -> None:
        for v in (self.input_per_m, self.output_per_m):
            if not (math.isfinite(v) and v >= 0):
                raise ValueError("prices must be finite and not negative")

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_m + output_tokens * self.output_per_m) / 1_000_000


@dataclass(frozen=True)
class RunSummary:
    id: int
    suite: str
    model: str
    started_at: float
    finished_at: float | None
    jobs: int
    errors: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


class StoreError(Exception):
    pass


class Store:
    def __init__(self, path: str | Path):
        self.db = None
        try:
            if str(path) != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(path))
            self.db.execute("PRAGMA foreign_keys = ON")
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, SCHEMA_VERSION):
                raise StoreError(f"{path}: database schema version {version} is not supported (expected {SCHEMA_VERSION})")
            if version == 0 and self.db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] > 0:
                raise StoreError(f"{path}: not a promptcheck database (it has other tables); refusing to modify it")
            self.db.executescript(_SCHEMA)
            self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.db.commit()
        except StoreError:
            self.close()
            raise
        except (sqlite3.DatabaseError, OSError) as e:
            self.close()
            raise StoreError(f"{path}: not a usable promptcheck database ({e})") from e

    def close(self) -> None:
        if self.db is not None:
            self.db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- cache -------------------------------------------------------------
    def cache_get(self, request: Request) -> Response | None:
        row = self.db.execute(
            "SELECT text, input_tokens, output_tokens FROM cache WHERE key = ?",
            (request_fingerprint(request),),
        ).fetchone()
        return Response(row[0], row[1], row[2], cached=True) if row else None

    def cache_put(self, request: Request, response: Response) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?, ?)",
            (request_fingerprint(request), request.model, response.text,
             response.input_tokens, response.output_tokens, time.time()),
        )
        self.db.commit()

    def cache_size(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def cache_clear(self) -> int:
        n = self.cache_size()
        self.db.execute("DELETE FROM cache")
        self.db.commit()
        return n

    # --- runs --------------------------------------------------------------
    def start_run(self, suite_name: str, model: str, prompt: str, config: RunConfig) -> int:
        cur = self.db.execute(
            "INSERT INTO runs (suite, model, prompt, config, started_at) VALUES (?, ?, ?, ?, ?)",
            (suite_name, model, prompt, json.dumps(asdict(config)),
             time.time()),
        )
        self.db.commit()
        return cur.lastrowid

    def finish_run(self, run_id: int, results: list[RunResult], pricing: Pricing = Pricing()) -> None:
        rows = []
        for r in results:
            # A cache hit costs nothing now, though its tokens are still recorded.
            cost = 0.0 if r.cached else pricing.cost(r.input_tokens, r.output_tokens)
            rows.append((run_id, r.case_id, r.repeat, r.output, r.error, r.attempts, r.seconds,
                         r.input_tokens, r.output_tokens, cost, int(r.cached)))
        with self.db:
            self.db.executemany("INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
            self.db.execute("UPDATE runs SET finished_at = ? WHERE id = ?", (time.time(), run_id))

    def save_grades(self, run_id: int, grades: list[JobGrade]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT INTO grades VALUES (?,?,?,?,?,?,?)",
                [(run_id, g.case_id, g.repeat, g.index, g.type, int(g.passed), g.detail) for g in grades],
            )

    def grades(self, run_id: int) -> list[JobGrade]:
        rows = self.db.execute(
            "SELECT case_id, repeat, idx, type, passed, detail FROM grades WHERE run_id = ? ORDER BY rowid", (run_id,)
        ).fetchall()
        return [JobGrade(c, r, i, t, bool(p), d) for c, r, i, t, p, d in rows]

    def results(self, run_id: int) -> list[RunResult]:
        if not self.db.execute("SELECT 1 FROM runs WHERE id = ?", (run_id,)).fetchone():
            raise StoreError(f"no run with id {run_id}")
        rows = self.db.execute(
            "SELECT case_id, repeat, output, error, attempts, seconds, input_tokens, output_tokens, cached "
            "FROM results WHERE run_id = ? ORDER BY rowid", (run_id,)
        ).fetchall()
        return [RunResult(c, rp, o, e, a, s, i, ot, bool(ch)) for c, rp, o, e, a, s, i, ot, ch in rows]

    def discard_run(self, run_id: int) -> None:
        """Remove a run that never finished, so it cannot be mistaken for a baseline."""
        with self.db:
            self.db.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def summary(self, run_id: int) -> RunSummary:
        return self.list_runs(1, run_id)[0]

    def list_runs(self, limit: int = 20, run_id: int | None = None) -> list[RunSummary]:
        rows = self.db.execute(
            """SELECT r.id, r.suite, r.model, r.started_at, r.finished_at,
                      COUNT(x.run_id), COALESCE(SUM(x.error IS NOT NULL), 0), COALESCE(SUM(x.cached), 0),
                      COALESCE(SUM(x.input_tokens), 0), COALESCE(SUM(x.output_tokens), 0),
                      COALESCE(SUM(x.cost_usd), 0)
               FROM runs r LEFT JOIN results x ON x.run_id = r.id
               WHERE (? IS NULL OR r.id = ?)
               GROUP BY r.id ORDER BY r.id DESC LIMIT ?""", (run_id, run_id, limit)
        ).fetchall()
        return [RunSummary(*row) for row in rows]


class CachedProvider:
    """Wraps a provider: answers from the cache when it can, stores successes.

    Failures are never cached, so a flaky call is retried next time instead of
    being remembered. Concurrent identical requests both miss and both call the
    provider; the second write replaces the first. That is wasteful but correct,
    and identical requests only occur for repeated samples, which differ in
    `sample` and therefore in key.
    """

    def __init__(self, inner: Provider, store: Store):
        self.inner = inner
        self.store = store

    async def complete(self, request: Request) -> Response:
        hit = self.store.cache_get(request)
        if hit is not None:
            return hit
        resp = await self.inner.complete(request)
        try:
            self.store.cache_put(request, resp)
        except sqlite3.Error:
            pass  # best effort: a paid-for answer must not become a failure because the cache is locked
        return resp
