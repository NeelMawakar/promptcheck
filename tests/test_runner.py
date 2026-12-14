import asyncio

import pytest

from promptcheck.cases import parse
from promptcheck.providers import FakeProvider, ProviderError, Request, request_fingerprint
from promptcheck.runner import RunConfig, run_suite

SUITE = """
name: s
model: fake
prompt: "Q: {{q}}"
params: {fake_latency: 0.02}
cases:
%s
"""


def suite(n=1, repeat=1):
    body = "\n".join(
        f"  - {{id: c{i}, vars: {{q: v{i}}}, repeat: {repeat}, expect: [{{type: exact, value: x}}]}}" for i in range(n)
    )
    return parse(SUITE % body)


def run(s, provider, **kw):
    sleeps = []

    async def fake_sleep(t):
        sleeps.append(t)

    cfg = RunConfig(**kw)
    return asyncio.run(run_suite(s, provider, cfg, sleep=fake_sleep)), sleeps


def test_results_ordered_and_rendered():
    res, _ = run(suite(3, repeat=2), FakeProvider())
    assert [(r.case_id, r.repeat) for r in res] == [(f"c{i}", j) for i in range(3) for j in range(2)]
    assert res[0].output == "echo: Q: v0" and res[0].ok and res[0].attempts == 1
    assert res[0].input_tokens == 2 and res[0].output_tokens == 3


def test_concurrency_limit_respected():
    p = FakeProvider()
    run(suite(10), p, concurrency=3)
    assert p.max_in_flight == 3
    p = FakeProvider()
    run(suite(10), p, concurrency=20)
    assert p.max_in_flight == 10


def test_retry_then_success_uses_exponential_backoff():
    p = FakeProvider(failures=[ProviderError("429", True), ProviderError("429", True)])
    res, sleeps = run(suite(), p, retries=2, backoff=1.0)
    assert res[0].ok and res[0].attempts == 3 and sleeps == [1.0, 2.0]


def test_retries_exhausted_reports_last_error():
    p = FakeProvider(failures=[ProviderError("busy", True)] * 5)
    res, sleeps = run(suite(), p, retries=2)
    assert res[0].error == "busy" and res[0].attempts == 3 and len(sleeps) == 2 and res[0].output is None


def test_non_retryable_error_is_not_retried():
    p = FakeProvider(failures=[ProviderError("bad key", False)])
    res, sleeps = run(suite(), p, retries=5)
    assert res[0].error == "bad key" and res[0].attempts == 1 and sleeps == [] and p.calls == 1


def test_timeout_is_retried_then_succeeds():
    calls = []

    class Slow:
        async def complete(self, request):
            calls.append(1)
            if len(calls) == 1:
                await asyncio.sleep(5)
            return await FakeProvider().complete(Request("m", "p"))

    s = suite()
    s = type(s)(**{**s.__dict__, "params": {}})
    res, _ = run(s, Slow(), timeout=0.05, retries=1)
    assert res[0].ok and res[0].attempts == 2


def test_timeout_exhausted():
    res, _ = run(suite(), FakeProvider(), timeout=0.001, retries=1)
    assert "timed out" in res[0].error and res[0].attempts == 2


def test_unexpected_exception_isolated_from_other_jobs():
    def responder(req):
        if "v1" in req.prompt:
            raise RuntimeError("boom")
        return "fine"

    res, _ = run(suite(3), FakeProvider(responder=responder))
    assert [r.ok for r in res] == [True, False, True]
    assert res[1].error == "RuntimeError: boom" and res[1].attempts == 1


def test_slot_released_during_backoff():
    # One slot. Job A fails once and backs off; B must still be able to run meanwhile.
    order = []

    class P:
        n = 0

        async def complete(self, request):
            order.append(request.prompt)
            if request.prompt.endswith("v0") and self.n == 0:
                self.n = 1
                raise ProviderError("x", True)
            return await FakeProvider().complete(request)

    s = suite(2)
    s = type(s)(**{**s.__dict__, "params": {}})

    async def go():
        async def sleep(t):
            await asyncio.sleep(0.05)

        return await run_suite(s, P(), RunConfig(concurrency=1, retries=1, backoff=1), sleep=sleep)

    res = asyncio.run(go())
    assert all(r.ok for r in res) and order == ["Q: v0", "Q: v1", "Q: v0"]


@pytest.mark.parametrize("kw", [{"concurrency": 0}, {"retries": -1}, {"timeout": 0}, {"backoff": -1}])
def test_config_validation(kw):
    with pytest.raises(ValueError):
        RunConfig(**kw)


def test_fingerprint_depends_on_every_field():
    base = Request("m", "p", "s", {"t": 0})
    fp = request_fingerprint(base)
    assert fp == request_fingerprint(Request("m", "p", "s", {"t": 0}))
    for other in [Request("m2", "p", "s", {"t": 0}), Request("m", "p2", "s", {"t": 0}),
                  Request("m", "p", "s2", {"t": 0}), Request("m", "p", "s", {"t": 1})]:
        assert request_fingerprint(other) != fp


def test_provider_own_timeout_error_is_not_our_deadline():
    p = FakeProvider(failures=[TimeoutError("socket timeout")])
    res, sleeps = run(suite(), p, timeout=30, retries=3)
    assert res[0].error == "TimeoutError: socket timeout" and res[0].attempts == 1 and sleeps == []


def test_outer_cancellation_cancels_provider_calls():
    p = FakeProvider()

    async def go():
        t = asyncio.ensure_future(run_suite(suite(3), p, RunConfig()))
        await asyncio.sleep(0.005)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        await asyncio.sleep(0.05)

    asyncio.run(go())
    assert p.in_flight == 0


@pytest.mark.parametrize("kw", [{"timeout": float("nan")}, {"backoff": float("inf")}, {"timeout": float("inf")}])
def test_non_finite_config_rejected(kw):
    with pytest.raises(ValueError):
        RunConfig(**kw)


def test_backoff_is_capped_and_cannot_overflow():
    p = FakeProvider(failures=[ProviderError("x", True)] * 2000)
    s = suite()
    s = type(s)(**{**s.__dict__, "params": {}})
    _, sleeps = run(s, p, retries=1500, backoff=0.5)
    assert max(sleeps) == 300.0 and len(sleeps) == 1500


def test_params_are_copied_per_request():
    seen = []

    def responder(req):
        req.params["touched"] = True
        seen.append(req)
        return "x"

    s = suite(2)
    run(s, FakeProvider(responder=responder))
    assert "touched" not in s.params
