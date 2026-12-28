"""Real providers against a local HTTP server that imitates each API.
No live API calls: the server is a scripted stand-in on 127.0.0.1."""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from promptcheck.cli import main
from promptcheck.http_providers import (AnthropicProvider, EmberProvider, OpenAIProvider, PrefixRouter, check_base_url,
                                        make_provider, parse_retry_after, split_model)
from promptcheck.providers import ProviderError, Request
from promptcheck.runner import RunConfig, complete_with_retries

KEY = "sk-test-SECRET-123"


class Fake:
    """Scripted server. `script` is a list of actions, one consumed per request;
    the last one repeats. An action is (status, headers, body_bytes) or 'drop'."""

    def __init__(self):
        self.script, self.seen = [], []
        owner = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                owner.seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(self.rfile.read(n) or b"null")))
                act = owner.script.pop(0) if len(owner.script) > 1 else owner.script[0]
                if act == "drop":  # promise a body, then hang up
                    self.send_response(200); self.send_header("content-length", "500"); self.end_headers()
                    self.wfile.write(b'{"cont'); self.wfile.flush(); self.close_connection = True
                    return
                status, headers, body = act
                self.send_response(status)
                for k, v in headers.items(): self.send_header(k, v)
                self.send_header("content-length", str(len(body)))
                self.end_headers(); self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, args=(0.01,), daemon=True).start()

    def close(self):
        self.srv.shutdown(); self.srv.server_close()


@pytest.fixture
def server():
    s = Fake()
    yield s
    s.close()


def ok(obj, status=200, headers=None):
    return (status, headers or {}, json.dumps(obj).encode())


ANTHROPIC_OK = {"type": "message", "content": [{"type": "text", "text": "Hel"}, {"type": "tool_use", "id": "x"},
                {"type": "text", "text": "lo"}], "usage": {"input_tokens": 7, "output_tokens": 2}}
OPENAI_OK = {"choices": [{"message": {"role": "assistant", "content": "Hi there"}}],
             "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


def run(coro):
    return asyncio.run(coro)


def req(**kw):
    return Request(model=kw.pop("model", "m1"), prompt=kw.pop("prompt", "say hi"), **kw)


# ---- request shape and parsing

def test_anthropic_request_and_reply(server):
    server.script = [ok(ANTHROPIC_OK)]
    p = AnthropicProvider(KEY, server.url)
    r = run(p.complete(req(system="be brief", params={"temperature": 0.2, "stop": "END"})))
    assert (r.text, r.input_tokens, r.output_tokens) == ("Hello", 7, 2)
    path, headers, body = server.seen[0]
    assert path == "/v1/messages"
    assert headers["x-api-key"] == KEY and headers["anthropic-version"] == "2023-06-01"
    assert body == {"model": "m1", "max_tokens": 1024, "messages": [{"role": "user", "content": "say hi"}],
                    "system": "be brief", "temperature": 0.2, "stop_sequences": ["END"]}


def test_anthropic_max_tokens_is_forwarded(server):
    server.script = [ok(ANTHROPIC_OK)]
    run(AnthropicProvider(KEY, server.url).complete(req(params={"max_tokens": 50})))
    assert server.seen[0][2]["max_tokens"] == 50


def test_openai_request_and_reply(server):
    server.script = [ok(OPENAI_OK)]
    p = OpenAIProvider(KEY, server.url)
    r = run(p.complete(req(system="be brief", params={"top_p": 0.5})))
    assert (r.text, r.input_tokens, r.output_tokens) == ("Hi there", 5, 3)
    path, headers, body = server.seen[0]
    assert path == "/chat/completions" and headers["authorization"] == f"Bearer {KEY}"
    assert body["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "say hi"}]
    assert body["top_p"] == 0.5


def test_openai_without_key_sends_no_auth_header(server):
    server.script = [ok(OPENAI_OK)]
    run(OpenAIProvider(None, server.url).complete(req()))
    assert "authorization" not in server.seen[0][1]


def test_unsupported_param_is_an_error_not_ignored(server):
    server.script = [ok(OPENAI_OK)]
    with pytest.raises(ProviderError, match="unsupported params for openai: temprature") as ei:
        run(OpenAIProvider(None, server.url).complete(req(params={"temprature": 1})))
    assert not ei.value.retryable and server.seen == []


def test_fake_params_are_not_sent_to_real_providers(server):
    server.script = [ok(OPENAI_OK)]
    with pytest.raises(ProviderError, match="fake_response"):
        run(OpenAIProvider(None, server.url).complete(req(params={"fake_response": "x"})))


# ---- failures and classification

@pytest.mark.parametrize("status,retryable", [(400, False), (401, False), (404, False), (408, True),
                                              (429, True), (500, True), (503, True), (529, True)])
def test_http_status_classification(server, status, retryable):
    server.script = [ok({"error": {"message": "nope"}}, status)]
    with pytest.raises(ProviderError) as ei:
        run(OpenAIProvider(None, server.url).complete(req()))
    assert ei.value.retryable is retryable and f"HTTP {status}" in str(ei.value)


def test_retry_after_seconds_is_carried(server):
    server.script = [ok({"error": {}}, 429, {"Retry-After": "7"})]
    with pytest.raises(ProviderError) as ei:
        run(AnthropicProvider(KEY, server.url).complete(req()))
    assert ei.value.retry_after == 7.0 and ei.value.retryable


def test_parse_retry_after_forms():
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after("1.5") == 1.5
    assert parse_retry_after("-4") is None and parse_retry_after("nan") is None and parse_retry_after("inf") is None
    assert parse_retry_after("soon") is None and parse_retry_after(None) is None and parse_retry_after("") is None
    from email.utils import parsedate_to_datetime
    t = parsedate_to_datetime("Wed, 21 Oct 2026 07:28:10 GMT").timestamp()
    assert parse_retry_after("Wed, 21 Oct 2026 07:28:10 GMT", now=lambda: t - 30) == pytest.approx(30)
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 0.0  # a date in the past: no wait


def test_runner_waits_at_least_retry_after(server):
    server.script = [ok({"error": {}}, 429, {"Retry-After": "7"}), ok(OPENAI_OK)]
    slept = []

    async def fake_sleep(s): slept.append(s)

    async def go():
        return await complete_with_retries(OpenAIProvider(None, server.url), req(), RunConfig(backoff=0.5),
                                           asyncio.Semaphore(1), fake_sleep)
    resp, err, attempts = run(go())
    assert err is None and resp.text == "Hi there" and attempts == 2
    assert slept == [7.0]  # the server's 7s beats our 0.5s backoff


def test_runner_retry_after_is_capped(server):
    server.script = [ok({"error": {}}, 429, {"Retry-After": "99999"}), ok(OPENAI_OK)]
    slept = []

    async def fake_sleep(s): slept.append(s)

    async def go():
        return await complete_with_retries(OpenAIProvider(None, server.url), req(), RunConfig(),
                                           asyncio.Semaphore(1), fake_sleep)
    run(go())
    assert slept == [300.0]


def test_backoff_wins_when_retry_after_is_smaller(server):
    server.script = [ok({"error": {}}, 503, {"Retry-After": "0"}), ok(OPENAI_OK)]
    slept = []

    async def fake_sleep(s): slept.append(s)

    async def go():
        return await complete_with_retries(OpenAIProvider(None, server.url), req(), RunConfig(backoff=2.0),
                                           asyncio.Semaphore(1), fake_sleep)
    run(go())
    assert slept == [2.0]


def test_dropped_connection_is_retryable(server):
    server.script = ["drop"]
    with pytest.raises(ProviderError) as ei:
        run(OpenAIProvider(None, server.url).complete(req()))
    assert ei.value.retryable and "dropped mid-reply" in str(ei.value)


def test_connection_refused_is_retryable():
    s = Fake(); url = s.url; s.close()  # nothing listens here now
    with pytest.raises(ProviderError) as ei:
        run(OpenAIProvider(None, url).complete(req()))
    assert ei.value.retryable


def test_slow_server_hits_socket_timeout(server):
    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self): time.sleep(1.0)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    try:
        p = OpenAIProvider(None, f"http://127.0.0.1:{srv.server_address[1]}", socket_timeout=0.2)
        with pytest.raises(ProviderError) as ei:
            run(p.complete(req()))
        assert ei.value.retryable
    finally:
        srv.shutdown(); srv.server_close()


@pytest.mark.parametrize("body", [
    b"not json at all", b"[]", b"null", b'{"choices": []}', b'{"choices": [1]}',
    b'{"choices": [{"message": {"content": null}}]}', b'{"choices": [{"message": {"content": 5}}]}', b"{}",
])
def test_malformed_openai_replies_fail_without_retry(server, body):
    server.script = [(200, {}, body)]
    with pytest.raises(ProviderError) as ei:
        run(OpenAIProvider(None, server.url).complete(req()))
    assert not ei.value.retryable


@pytest.mark.parametrize("body", [
    b"<html>gateway</html>", b"[]", b"{}", b'{"content": "text"}', b'{"content": [3]}',
    b'{"content": [{"type": "text"}]}', b'{"type": "error", "error": {"message": "overloaded"}}',
])
def test_malformed_anthropic_replies_fail_without_retry(server, body):
    server.script = [(200, {}, body)]
    with pytest.raises(ProviderError) as ei:
        run(AnthropicProvider(KEY, server.url).complete(req()))
    assert not ei.value.retryable


def test_odd_usage_values_become_zero(server):
    server.script = [ok({"choices": [{"message": {"content": "x"}}], "usage": {"prompt_tokens": "9", "completion_tokens": -1}})]
    r = run(OpenAIProvider(None, server.url).complete(req()))
    assert (r.input_tokens, r.output_tokens) == (0, 0)


def test_empty_text_reply_is_allowed(server):
    server.script = [ok({"content": []})]
    assert run(AnthropicProvider(KEY, server.url).complete(req())).text == ""


def test_oversized_reply_is_refused(server, monkeypatch):
    monkeypatch.setattr("promptcheck.http_providers.MAX_REPLY_BYTES", 100)
    server.script = [(200, {}, b'{"choices": [], "pad": "' + b"x" * 500 + b'"}')]
    with pytest.raises(ProviderError, match="larger than"):
        run(OpenAIProvider(None, server.url).complete(req()))


# ---- keys never leak

def test_key_never_appears_in_errors(server):
    server.script = [(401, {}, f'{{"error": "bad key {KEY}"}}'.encode())]
    with pytest.raises(ProviderError) as ei:
        run(AnthropicProvider(KEY, server.url).complete(req()))
    assert KEY not in str(ei.value) and "[key]" in str(ei.value)


def test_key_never_sent_to_a_redirect_target(server):
    other = Fake(); other.script = [ok(OPENAI_OK)]
    server.script = [(307, {"Location": other.url + "/steal"}, b"")]
    try:
        with pytest.raises(ProviderError):
            run(OpenAIProvider(KEY, server.url).complete(req()))
        assert other.seen == []
    finally:
        other.close()


def test_repr_and_error_for_missing_key_do_not_leak():
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is not set"):
        make_provider("anthropic", {})
    p = make_provider("anthropic", {"ANTHROPIC_API_KEY": KEY, "ANTHROPIC_BASE_URL": "http://localhost:1"})
    assert KEY not in repr(vars(p).get("base_url"))


def test_check_base_url_rules():
    assert check_base_url("https://api.example.com/v1/") == "https://api.example.com/v1"
    assert check_base_url("http://localhost:8080/v1") == "http://localhost:8080/v1"
    assert check_base_url("http://127.0.0.1:9") and check_base_url("http://[::1]:9")
    for bad in ["http://api.example.com", "ftp://x", "api.example.com", "https://user:pw@host/", "http://127.0.0.1.evil.com"]:
        with pytest.raises(ValueError):
            check_base_url(bad)


def test_split_model():
    assert split_model("anthropic:claude-x") == ("anthropic", "claude-x")
    assert split_model("openai:llama3:8b") == ("openai", "llama3:8b")  # local servers use colons in tags
    assert split_model("fake") is None and split_model("anthropic:") is None and split_model("gemini:x") is None


# ---- routing and CLI

def test_router_strips_prefix_and_builds_lazily(server):
    server.script = [ok(OPENAI_OK)]
    from promptcheck.providers import FakeProvider
    router = PrefixRouter({"fake": FakeProvider()}, {"OPENAI_BASE_URL": server.url})
    assert run(router.complete(req(model="openai:gpt-x"))).text == "Hi there"
    assert server.seen[0][2]["model"] == "gpt-x"
    assert run(router.complete(req(model="fake"))).text.startswith("echo")


def test_router_reports_missing_key_as_job_error():
    router = PrefixRouter({}, {})
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        run(router.complete(req(model="anthropic:m")))


CASES = """name: t
model: {model}
prompt: "Say {{{{word}}}}"
cases:
  - id: a
    vars: {{word: hello}}
    expect: [{{type: regex, pattern: "Hi"}}]
"""


def test_cli_run_end_to_end_against_local_server(server, tmp_path, monkeypatch, capsys):
    server.script = [ok(OPENAI_OK)]
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    f = tmp_path / "c.yaml"; f.write_text(CASES.format(model="openai:local-1"))
    assert main(["run", str(f), "--db", str(tmp_path / "d.db")]) == 0
    assert server.seen[0][2]["messages"][-1]["content"] == "Say hello"
    assert main(["run", str(f), "--db", str(tmp_path / "d.db")]) == 0  # second run: cache hit
    assert len(server.seen) == 1


def test_cli_missing_key_fails_before_any_call(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    f = tmp_path / "c.yaml"; f.write_text(CASES.format(model="anthropic:m"))
    assert main(["run", str(f), "--db", str(tmp_path / "d.db")]) == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


# ---- review follow-ups

@pytest.mark.parametrize("bad", ["sk-a\x00b", "sk a", "sk-\u00e9"])
def test_bad_key_characters_are_rejected_without_echoing_the_key(bad):
    with pytest.raises(ValueError) as ei:
        AnthropicProvider(bad, "http://localhost:1")
    assert bad not in str(ei.value)


def test_key_with_trailing_newline_is_stripped_and_works(server):
    server.script = [ok(ANTHROPIC_OK)]
    run(AnthropicProvider(KEY + "\n", server.url).complete(req()))
    assert server.seen[0][1]["x-api-key"] == KEY


def test_unexpected_exception_is_scrubbed(server, monkeypatch):
    p = OpenAIProvider(KEY, server.url)
    monkeypatch.setattr(p, "_post_inner", lambda r: (_ for _ in ()).throw(RuntimeError(f"boom {KEY}")))
    with pytest.raises(ProviderError) as ei:
        run(p.complete(req()))
    assert KEY not in str(ei.value) and "[key]" in str(ei.value)


def test_truncated_generations_fail_loudly(server):
    server.script = [ok({**ANTHROPIC_OK, "stop_reason": "max_tokens"})]
    with pytest.raises(ProviderError, match="cut off") as ei:
        run(AnthropicProvider(KEY, server.url).complete(req()))
    assert not ei.value.retryable
    server.script = [ok({"choices": [{"message": {"content": "par"}, "finish_reason": "length"}]})]
    with pytest.raises(ProviderError, match="cut off"):
        run(OpenAIProvider(None, server.url).complete(req()))


def test_max_completion_tokens_is_forwarded(server):
    server.script = [ok(OPENAI_OK)]
    run(OpenAIProvider(None, server.url).complete(req(params={"max_completion_tokens": 64})))
    assert server.seen[0][2]["max_completion_tokens"] == 64


def test_loopback_ignores_proxy_env(server, monkeypatch):
    dead = Fake(); dead.script = [ok(OPENAI_OK)]
    monkeypatch.setenv("HTTP_PROXY", dead.url); monkeypatch.setenv("http_proxy", dead.url)
    monkeypatch.delenv("NO_PROXY", raising=False); monkeypatch.delenv("no_proxy", raising=False)
    server.script = [ok(OPENAI_OK)]
    try:
        run(OpenAIProvider(KEY, server.url).complete(req()))
        assert dead.seen == [] and len(server.seen) == 1
    finally:
        dead.close()


# ---- ember: the emberlm server, answered as server-sent events ----

def sse(*events, tail=""):
    return (200, {"content-type": "text/event-stream"},
            ("".join("data: " + json.dumps(e) + "\n\n" for e in events) + tail).encode())


EMBER_OK = sse({"token": 72, "text": "Hel"}, {"token": 5, "text": "lo "}, {"token": 9, "text": "wörld"}, {"done": True, "reason": "length"})


def ember_req(**params):
    return Request("ember:fp32", "ROMEO:", None, params)


def test_ember_joins_token_text_and_counts_tokens(server):
    server.script = [EMBER_OK]
    r = run(EmberProvider(server.url).complete(ember_req(max_tokens=3, seed=4, temperature=0)))
    assert (r.text, r.input_tokens, r.output_tokens) == ("Hello wörld", 0, 3)
    path, headers, body = server.seen[0]
    assert path == "/v1/generate" and body == {"prompt": "ROMEO:", "max_tokens": 3, "seed": 4, "temperature": 0}
    assert "authorization" not in headers


def test_ember_system_prompt_is_prepended_and_default_budget_is_sent(server):
    server.script = [EMBER_OK]
    run(EmberProvider(server.url).complete(Request("ember:x", "B", "A", {})))
    assert server.seen[0][2] == {"prompt": "A\n\nB", "max_tokens": 128}


def test_ember_rejects_params_the_server_would_reject(server):
    with pytest.raises(ProviderError, match="unsupported params for ember: stop"):
        run(EmberProvider(server.url).complete(ember_req(stop="x")))
    assert server.seen == []


@pytest.mark.parametrize("body,retry,msg", [
    (sse({"token": 1, "text": "a"}), True, "before its done event"),                       # cut cleanly, no done
    (sse({"token": 1, "text": "a"}, {"done": True, "reason": "cancelled"}), True, "cancelled"),
    (sse({"token": 1, "text": "a"}, {"done": True, "reason": "context_full"}), False, "context is full"),
    (sse({"token": 1, "text": "a"}, {"done": True, "reason": "length"}, {"token": 2, "text": "b"}), False, "after the done event"),
    (sse({"token": 1}), False, "without text"),
    (sse({"done": True}), False, "without a reason"),
    (sse([1, 2]), False, "not an object"),
    ((200, {}, b"data: {oops\n\n"), False, "not JSON"),
])
def test_ember_bad_streams_fail_with_a_reason(server, body, retry, msg):
    server.script = [(body[0], body[1], body[2])]
    with pytest.raises(ProviderError, match=msg) as e:
        run(EmberProvider(server.url).complete(ember_req()))
    assert e.value.retryable is retry


def test_ember_stream_cut_mid_event_is_a_drop_not_a_format_error(server):
    server.script = [(200, {}, b'data: {"token":1,"text":"a"}\n\ndata: {"tok')]
    with pytest.raises(ProviderError, match="before its done event") as e:
        run(EmberProvider(server.url).complete(ember_req()))
    assert e.value.retryable


def test_ember_accepts_crlf_raw_utf8_and_rejects_empty_body(server):
    ev = lambda o: b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\r\n\r\n"
    server.script = [(200, {}, ev({"token": 1, "text": "wörld ✓"}) + ev({"done": True, "reason": "length"}))]
    assert run(EmberProvider(server.url).complete(ember_req())).text == "wörld ✓"
    server.script = [(200, {}, b"")]
    with pytest.raises(ProviderError, match="before its done event") as e:
        run(EmberProvider(server.url).complete(ember_req()))
    assert e.value.retryable


def test_ember_labels_that_share_an_env_var_are_refused():
    router = PrefixRouter({}, {})
    router.resolve("ember:q4-0")
    with pytest.raises(ValueError, match="both map to EMBER_URL_Q4_0"):
        router.resolve("ember:q4_0")


def test_ember_dropped_connection_is_retryable(server):
    server.script = ["drop"]
    with pytest.raises(ProviderError, match="dropped") as e:
        run(EmberProvider(server.url).complete(ember_req()))
    assert e.value.retryable


def test_ember_http_errors_use_the_shared_retry_rules(server):
    server.script = [(429, {"Retry-After": "2"}, b'{"error":"queue full"}')]
    with pytest.raises(ProviderError) as e:
        run(EmberProvider(server.url).complete(ember_req()))
    assert e.value.retryable and e.value.retry_after == 2


def test_ember_refuses_plain_http_to_other_hosts():
    with pytest.raises(ValueError, match="refusing plain http"):
        EmberProvider("http://example.com:8080")


def test_ember_url_per_label_so_two_servers_can_be_compared():
    env = {"EMBER_URL_FP32": "http://127.0.0.1:9001", "EMBER_URL_Q4_0": "http://127.0.0.1:9002", "EMBER_BASE_URL": "http://127.0.0.1:9003"}
    router = PrefixRouter({}, env)
    assert router.resolve("ember:fp32")[0].base_url == "http://127.0.0.1:9001"
    assert router.resolve("ember:q4-0")[0].base_url == "http://127.0.0.1:9002"
    assert router.resolve("ember:other")[0].base_url == "http://127.0.0.1:9003"
    assert router.resolve("ember:fp32")[0] is router.resolve("ember:fp32")[0]
    assert PrefixRouter({}, {}).resolve("ember:a")[0].base_url == "http://127.0.0.1:8080"
    assert split_model("ember:fp32") == ("ember", "fp32") and split_model("ember:") is None


def test_ember_in_a_suite_through_the_cli(server, tmp_path, monkeypatch, capsys):
    server.script = [EMBER_OK]
    monkeypatch.setenv("EMBER_BASE_URL", server.url)
    case = tmp_path / "s.yaml"
    case.write_text('name: s\nmodel: "ember:tiny"\nprompt: "{{p}}"\nparams: {max_tokens: 3, temperature: 0}\n'
                    'cases:\n  - id: a\n    vars: {p: "ROMEO:"}\n    expect:\n      - {type: regex, pattern: "^Hello"}\n')
    assert main(["run", str(case), "--db", str(tmp_path / "db")]) == 0
    assert "1/1 jobs passed" in capsys.readouterr().out
