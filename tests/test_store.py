import asyncio
import sqlite3

import pytest

from promptcheck.cases import parse
from promptcheck.cli import main
from promptcheck.providers import FakeProvider, ProviderError, Request, Response, request_fingerprint
from promptcheck.runner import RunConfig, run_suite
from promptcheck.store import CachedProvider, Pricing, Store, StoreError

SUITE = parse("""
name: s
model: fake
prompt: "Q: {{q}}"
cases:
  - {id: a, vars: {q: one}, repeat: 3, expect: [{type: exact, value: x}]}
  - {id: b, vars: {q: two}, expect: [{type: exact, value: x}]}
""")
CFG = RunConfig(retries=0, backoff=0)


def run(provider):
    return asyncio.run(run_suite(SUITE, provider, CFG))


def test_second_run_is_served_from_cache():
    with Store(":memory:") as store:
        fake = FakeProvider()
        first = run(CachedProvider(fake, store))
        assert fake.calls == 4 and not any(r.cached for r in first)
        second = run(CachedProvider(fake, store))
        assert fake.calls == 4  # nothing new
        assert all(r.cached for r in second)
        assert [r.output for r in second] == [r.output for r in first]
        assert [r.input_tokens for r in second] == [r.input_tokens for r in first]


def test_repeats_are_distinct_cache_entries():
    # Otherwise repeat: 3 would measure nothing: one answer served three times.
    with Store(":memory:") as store:
        fake = FakeProvider(responder=lambda req: f"sample {req.sample}")
        out = run(CachedProvider(fake, store))
        assert sorted(r.output for r in out if r.case_id == "a") == ["sample 0", "sample 1", "sample 2"]
        assert store.cache_size() == 4


@pytest.mark.parametrize("change", [
    dict(model="other"), dict(prompt="p2"), dict(system="s"), dict(params={"t": 1}), dict(sample=1),
])
def test_any_request_change_misses(change):
    base = dict(model="m", prompt="p", system=None, params={}, sample=0)
    with Store(":memory:") as store:
        store.cache_put(Request(**base), Response("hi", 1, 1))
        assert store.cache_get(Request(**base)).text == "hi"
        assert store.cache_get(Request(**{**base, **change})) is None


def test_param_order_does_not_matter():
    a = Request("m", "p", params={"x": 1, "y": 2})
    b = Request("m", "p", params={"y": 2, "x": 1})
    assert request_fingerprint(a) == request_fingerprint(b)


def test_failures_are_not_cached():
    with Store(":memory:") as store:
        fake = FakeProvider(failures=[ProviderError("boom")])
        r = run(CachedProvider(fake, store))
        assert sum(not x.ok for x in r) == 1
        assert store.cache_size() == 3
        again = run(CachedProvider(fake, store))  # the failed job now succeeds
        assert all(x.ok for x in again) and sum(x.cached for x in again) == 3


def test_run_roundtrip_and_cost():
    with Store(":memory:") as store:
        fake = FakeProvider()
        pricing = Pricing(input_per_m=1_000_000, output_per_m=2_000_000)  # $1 and $2 per token
        for _ in range(2):
            rid = store.start_run("s", "fake", "Q", CFG)
            res = run(CachedProvider(fake, store))
            store.finish_run(rid, res, pricing)
            assert store.results(rid) == res
        first, second = store.list_runs()[1], store.list_runs()[0]
        assert first.jobs == 4 and first.cache_hits == 0 and first.cost_usd > 0
        assert second.cache_hits == 4 and second.cost_usd == 0  # hits are free
        assert second.input_tokens == first.input_tokens  # but tokens are still recorded


def test_errors_are_stored():
    with Store(":memory:") as store:
        rid = store.start_run("s", "fake", "Q", CFG)
        res = run(FakeProvider(failures=[ProviderError("nope")]))
        store.finish_run(rid, res)
        stored = store.results(rid)
        assert [r.error for r in stored].count("nope") == 1
        assert store.list_runs()[0].errors == 1


def test_unknown_run():
    with Store(":memory:") as store, pytest.raises(StoreError, match="no run with id 9"):
        store.results(9)


def test_persists_on_disk_and_creates_directory(tmp_path):
    path = tmp_path / "deep" / "dir" / "p.db"
    with Store(path) as s:
        s.cache_put(Request("m", "p"), Response("x", 1, 1))
    with Store(path) as s:
        assert s.cache_get(Request("m", "p")).text == "x"


def test_rejects_non_database_and_future_schema(tmp_path):
    junk = tmp_path / "junk.db"
    junk.write_text("this is not sqlite " * 50)
    with pytest.raises(StoreError, match="not a usable"):
        Store(junk)
    newer = tmp_path / "new.db"
    c = sqlite3.connect(newer)
    c.execute("PRAGMA user_version = 99")
    c.commit()
    c.close()
    with pytest.raises(StoreError, match="version 99"):
        Store(newer)


def test_cache_clear():
    with Store(":memory:") as s:
        s.cache_put(Request("m", "p"), Response("x"))
        assert s.cache_clear() == 1 and s.cache_size() == 0


def test_cli_run_caches_and_lists(tmp_path, capsys):
    f = tmp_path / "c.yaml"
    f.write_text('name: t\nmodel: fake\nprompt: "{{x}}"\ncases:\n  - {id: a, vars: {x: hi}, expect: [{type: regex, pattern: echo}]}\n')
    db = str(tmp_path / "db.sqlite")
    assert main(["run", str(f), "--db", db, "--price-in", "10"]) == 0
    assert "0 cache hits" in capsys.readouterr().out
    assert main(["run", str(f), "--db", db]) == 0
    assert "1 cache hits" in capsys.readouterr().out
    assert main(["run", str(f), "--db", db, "--no-cache"]) == 0
    assert "0 cache hits" in capsys.readouterr().out
    assert main(["runs", "--db", db]) == 0
    assert capsys.readouterr().out.count("\tt\tfake") == 3
    assert main(["runs", "--db", db, "--clear-cache"]) == 0
    assert "cleared 1" in capsys.readouterr().out


def test_cli_bad_db(tmp_path, capsys):
    junk = tmp_path / "j.db"
    junk.write_text("x" * 500)
    f = tmp_path / "c.yaml"
    f.write_text('name: t\nmodel: fake\nprompt: "p"\ncases:\n  - {id: a, vars: {}, expect: [{type: regex, pattern: echo}]}\n')
    assert main(["run", str(f), "--db", str(junk)]) == 2
    assert "not a usable" in capsys.readouterr().err


def _ok_file(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text('name: t\nmodel: fake\nprompt: "p"\ncases:\n  - {id: a, vars: {}, expect: [{type: regex, pattern: echo}]}\n')
    return str(f)


def test_foreign_sqlite_file_is_refused_untouched(tmp_path, capsys):
    db = tmp_path / "foreign.db"
    c = sqlite3.connect(db)
    c.execute("create table users(y)")
    c.commit()
    c.close()
    assert main(["run", _ok_file(tmp_path), "--db", str(db)]) == 2
    assert "refusing to modify" in capsys.readouterr().err
    c = sqlite3.connect(db)
    assert [r[0] for r in c.execute("select name from sqlite_master")] == ["users"]


def test_db_path_under_a_file_is_a_clean_error(tmp_path, capsys):
    (tmp_path / "f").write_text("x")
    assert main(["run", _ok_file(tmp_path), "--db", str(tmp_path / "f" / "x.db")]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_interrupted_run_leaves_no_empty_run(tmp_path, monkeypatch):
    import promptcheck.cli as cli

    async def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_suite", boom)
    db = str(tmp_path / "d.db")
    with pytest.raises(KeyboardInterrupt):
        main(["run", _ok_file(tmp_path), "--db", db])
    with Store(db) as s:
        assert s.list_runs() == []


@pytest.mark.parametrize("flag", ["nan", "-1", "inf"])
def test_bad_prices_rejected(tmp_path, capsys, flag):
    assert main(["run", _ok_file(tmp_path), "--db", str(tmp_path / "d.db"), "--price-in", flag]) == 2
    assert "prices" in capsys.readouterr().err


def test_cli_prints_cost_and_cache_hit_is_free(tmp_path, capsys):
    args = ["run", _ok_file(tmp_path), "--db", str(tmp_path / "d.db"), "--price-in", "1000000", "--price-out", "0"]
    main(args)
    first = capsys.readouterr().out
    assert "$0.0000" not in first
    main(args)
    assert "$0.0000" in capsys.readouterr().out


def test_no_cache_does_not_write_cache(tmp_path):
    db = str(tmp_path / "d.db")
    main(["run", _ok_file(tmp_path), "--db", db, "--no-cache"])
    with Store(db) as s:
        assert s.cache_size() == 0


def test_locked_cache_write_does_not_fail_the_job():
    class Locked(Store):
        def cache_put(self, *a):
            raise sqlite3.OperationalError("database is locked")

    with Locked(":memory:") as s:
        out = run(CachedProvider(FakeProvider(), s))
        assert all(r.ok for r in out)
