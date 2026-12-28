"""Real model providers over HTTP: Anthropic's Messages API and the OpenAI-style
chat completions API (which many local servers also speak).

Standard library only (urllib in a worker thread), so there is no new dependency.
Design rules, each pinned by a test:
  * Keys come only from environment variables. They are never written to disk,
    never put in an error message, and never sent to a redirect target.
  * A key is only sent over https, or over plain http to a loopback address.
  * 429, 5xx and dropped connections are retryable; 429/503 `Retry-After` is
    passed to the runner, which waits at least that long.
  * Malformed replies fail the job with a short reason; they are not retried.

Model names pick the provider: `anthropic:<model>`, `openai:<model>` or `ember:<label>`.
"""
from __future__ import annotations

import asyncio
import email.utils
import http.client
import ipaddress
import json
import math
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from .providers import Provider, ProviderError, Request, Response

MAX_REPLY_BYTES = 8 * 1024 * 1024
# Below the runner's default 30 s attempt deadline is not possible for slow models, so this is
# generous; a timed-out attempt leaves its worker thread running until this expires.
DEFAULT_SOCKET_TIMEOUT = 120.0
ANTHROPIC_VERSION = "2023-06-01"
# Request params we know how to forward. Anything else is an error, not silently dropped:
# a typo like `temprature` would otherwise change what is being measured without a sign.
SAMPLING_PARAMS = {"temperature", "top_p", "max_tokens", "max_completion_tokens", "stop"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a redirect could carry the key to another host
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)
# Loopback targets bypass HTTP(S)_PROXY so a key sent over plain http never goes to a proxy.
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def parse_retry_after(value: str | None, now: Callable[[], float] = time.time) -> float | None:
    """Retry-After is either delay-seconds or an HTTP date. Returns seconds >= 0, or None."""
    if not value:
        return None
    value = value.strip()
    try:
        secs = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        return max(0.0, when.timestamp() - now())
    return secs if math.isfinite(secs) and secs >= 0 else None


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_base_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"base URL {url!r} must start with http:// or https:// and name a host")
    if parts.scheme == "http" and not _is_loopback(parts.hostname):
        raise ValueError(f"refusing plain http to {parts.hostname}: use https (http is allowed only for localhost)")
    if parts.username or parts.password:
        raise ValueError("put credentials in the environment, not in the base URL")
    return url.rstrip("/")


class _HttpProvider:
    name = "http"

    def __init__(self, base_url: str, api_key: str | None, socket_timeout: float = DEFAULT_SOCKET_TIMEOUT):
        self.base_url = check_base_url(base_url)
        key = api_key.strip() if api_key else None
        if key and not (key.isascii() and key.isprintable() and " " not in key):
            raise ValueError("the API key contains spaces or non-printable/non-ASCII characters; check the environment variable")
        self._key = key or None
        self._direct = _is_loopback(urllib.parse.urlsplit(self.base_url).hostname or "")
        self.socket_timeout = socket_timeout

    # subclasses fill these in
    def _endpoint(self) -> str: raise NotImplementedError
    def _headers(self) -> dict[str, str]: raise NotImplementedError
    def _body(self, request: Request) -> dict[str, Any]: raise NotImplementedError
    def _parse(self, data: Any) -> Response: raise NotImplementedError

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "[key]") if self._key else text

    def _params(self, request: Request) -> dict[str, Any]:
        bad = sorted(set(request.params) - SAMPLING_PARAMS)
        if bad:
            raise ProviderError(f"unsupported params for {self.name}: {', '.join(bad)} "
                                f"(supported: {', '.join(sorted(SAMPLING_PARAMS))})")
        return dict(request.params)

    def _post(self, request: Request) -> Response:
        try:
            return self._post_inner(request)
        except ProviderError:
            raise
        except Exception as e:  # last resort: never let a library message carry the key out
            raise ProviderError(f"{self.name} request failed: {type(e).__name__}: {self._scrub(str(e))[:200]}") from None

    def _post_inner(self, request: Request) -> Response:
        body = json.dumps(self._body(request)).encode()
        req = urllib.request.Request(self._endpoint(), data=body, method="POST",
                                     headers={"content-type": "application/json", **self._headers()})
        try:
            with (_DIRECT_OPENER if self._direct else _OPENER).open(req, timeout=self.socket_timeout) as resp:
                raw = resp.read(MAX_REPLY_BYTES + 1)
                promised = resp.headers.get("Content-Length")
        except urllib.error.HTTPError as e:
            snippet = self._scrub(e.read(500).decode("utf-8", "replace").strip())
            code = e.code
            retryable = code in (408, 409, 429) or code >= 500
            raise ProviderError(f"{self.name} HTTP {code}: {snippet[:300]}", retryable,
                                parse_retry_after(e.headers.get("Retry-After"))) from None
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, socket.timeout, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise ProviderError(f"{self.name} connection failed: {type(reason).__name__}: {self._scrub(str(reason))}", True) from None
        if len(raw) > MAX_REPLY_BYTES:
            raise ProviderError(f"{self.name} reply larger than {MAX_REPLY_BYTES} bytes")
        if promised and promised.isdigit() and len(raw) < int(promised):
            # read(n) does not raise when the peer hangs up early, so check the length ourselves
            raise ProviderError(f"{self.name} connection dropped mid-reply ({len(raw)} of {promised} bytes)", True)
        return self._decode(raw)

    def _decode(self, raw: bytes) -> Response:
        try:
            data = json.loads(raw)
        except ValueError:
            raise ProviderError(f"{self.name} returned a reply that is not JSON") from None
        return self._parse(data)

    async def complete(self, request: Request) -> Response:
        return await asyncio.to_thread(self._post, request)


def _need(cond: bool, what: str, name: str) -> None:
    if not cond:
        raise ProviderError(f"malformed {name} reply: {what}")


def _count(usage: Any, key: str) -> int:
    v = usage.get(key) if isinstance(usage, dict) else None
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


class AnthropicProvider(_HttpProvider):
    """Messages API: POST {base}/v1/messages."""
    name = "anthropic"

    def __init__(self, api_key: str, base_url: str = "https://api.anthropic.com", socket_timeout: float = DEFAULT_SOCKET_TIMEOUT):
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        super().__init__(base_url, api_key, socket_timeout)

    def _endpoint(self) -> str:
        return self.base_url + "/v1/messages"

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._key or "", "anthropic-version": ANTHROPIC_VERSION}

    def _body(self, request: Request) -> dict[str, Any]:
        p = self._params(request)
        body: dict[str, Any] = {"model": request.model, "max_tokens": p.pop("max_tokens", 1024),
                                "messages": [{"role": "user", "content": request.prompt}]}
        if "stop" in p:
            stop = p.pop("stop")
            body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
        body.update(p)
        if request.system:
            body["system"] = request.system
        return body

    def _parse(self, data: Any) -> Response:
        _need(isinstance(data, dict), "not an object", self.name)
        if data.get("type") == "error":
            err = data.get("error")
            msg = err.get("message") if isinstance(err, dict) else None
            raise ProviderError(f"anthropic error: {self._scrub(str(msg))[:300]}")
        content = data.get("content")
        _need(isinstance(content, list), "no content list", self.name)
        parts = []
        for block in content:
            _need(isinstance(block, dict), "content block is not an object", self.name)
            if block.get("type") == "text":
                _need(isinstance(block.get("text"), str), "text block without text", self.name)
                parts.append(block["text"])
        if data.get("stop_reason") == "max_tokens":
            raise ProviderError("anthropic reply was cut off at max_tokens; raise params.max_tokens")
        usage = data.get("usage")
        return Response("".join(parts), _count(usage, "input_tokens"), _count(usage, "output_tokens"))


class OpenAIProvider(_HttpProvider):
    """Chat completions: POST {base}/chat/completions. `base_url` includes the version
    (default https://api.openai.com/v1). The key is optional because local servers often have none."""
    name = "openai"

    def __init__(self, api_key: str | None = None, base_url: str = "https://api.openai.com/v1",
                 socket_timeout: float = DEFAULT_SOCKET_TIMEOUT):
        super().__init__(base_url, api_key, socket_timeout)

    def _endpoint(self) -> str:
        return self.base_url + "/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._key}"} if self._key else {}

    def _body(self, request: Request) -> dict[str, Any]:
        messages = ([{"role": "system", "content": request.system}] if request.system else [])
        messages.append({"role": "user", "content": request.prompt})
        return {"model": request.model, "messages": messages, **self._params(request)}

    def _parse(self, data: Any) -> Response:
        _need(isinstance(data, dict), "not an object", self.name)
        if isinstance(data.get("error"), dict):
            raise ProviderError(f"openai error: {self._scrub(str(data['error'].get('message')))[:300]}")
        choices = data.get("choices")
        _need(isinstance(choices, list) and choices and isinstance(choices[0], dict), "no choices", self.name)
        msg = choices[0].get("message")
        _need(isinstance(msg, dict) and isinstance(msg.get("content"), str), "choice has no text content", self.name)
        if choices[0].get("finish_reason") == "length":
            raise ProviderError("openai reply was cut off by the token limit; raise params.max_tokens")
        usage = data.get("usage")
        return Response(msg["content"], _count(usage, "prompt_tokens"), _count(usage, "completion_tokens"))


class EmberProvider(_HttpProvider):
    """The emberlm server (https://github.com/NeelMawakar/emberlm): POST {base}/v1/generate, answered as a
    stream of server-sent events, `data: {"token":N,"text":"..."}` per token and a final `data: {"done":true,"reason":"..."}`.

    It is a raw language model, not a chat model: the prompt is continued as written (a system prompt is put
    in front of it, then a blank line). It takes no key and speaks plain http, so it is for loopback only.
    The stream is complete only if the `done` event arrived; a reply that stops before it is a dropped
    connection and is retried. Input tokens are not reported by the server and are recorded as 0."""
    name = "ember"
    PARAMS = {"temperature", "top_p", "max_tokens", "seed"}

    def __init__(self, base_url: str = "http://127.0.0.1:8080", socket_timeout: float = DEFAULT_SOCKET_TIMEOUT):
        super().__init__(base_url, None, socket_timeout)

    def _endpoint(self) -> str:
        return self.base_url + "/v1/generate"

    def _headers(self) -> dict[str, str]:
        return {}

    def _body(self, request: Request) -> dict[str, Any]:
        bad = sorted(set(request.params) - self.PARAMS)
        if bad:
            raise ProviderError(f"unsupported params for ember: {', '.join(bad)} (supported: {', '.join(sorted(self.PARAMS))})")
        prompt = f"{request.system}\n\n{request.prompt}" if request.system else request.prompt
        return {"prompt": prompt, "max_tokens": 128, **request.params}  # the model name only labels the server

    def _decode(self, raw: bytes) -> Response:
        text, tokens, reason = [], 0, None
        lines = [l for l in raw.decode("utf-8", "replace").split("\n") if l.startswith("data:")]
        for i, line in enumerate(lines):
            try:
                ev = json.loads(line[5:])
            except ValueError:
                if i == len(lines) - 1 and reason is None and not raw.endswith(b"\n"):
                    break  # the stream was cut in the middle of an event: a dropped connection
                raise ProviderError("malformed ember reply: an event is not JSON") from None
            _need(isinstance(ev, dict), "event is not an object", self.name)
            if reason is not None:
                raise ProviderError("malformed ember reply: data after the done event")
            if ev.get("done") is True:
                reason = ev.get("reason")
                _need(isinstance(reason, str), "done event without a reason", self.name)
            else:
                _need(isinstance(ev.get("text"), str), "token event without text", self.name)
                text.append(ev["text"])
                tokens += 1
        if reason is None:
            raise ProviderError("ember stream ended before its done event (connection dropped)", True)
        if reason == "cancelled":
            raise ProviderError("ember cancelled the request", True)
        if reason == "context_full":
            raise ProviderError("ember reply was cut off because the context is full; shorten the prompt or max_tokens")
        return Response("".join(text), 0, tokens)


PREFIXES = ("anthropic", "openai", "ember")


def split_model(model: str) -> tuple[str, str] | None:
    """'anthropic:claude-x' -> ('anthropic', 'claude-x'); None if no known prefix."""
    prefix, sep, name = model.partition(":")
    return (prefix, name) if sep and prefix in PREFIXES and name else None


def make_provider(prefix: str, env: dict[str, str] | None = None) -> Provider:
    """Build a real provider from environment variables. Raises ValueError with a
    plain message (never containing a key) when it cannot be configured."""
    env = os.environ if env is None else env
    if prefix == "anthropic":
        return AnthropicProvider(env.get("ANTHROPIC_API_KEY", ""), env.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com")
    if prefix == "openai":
        return OpenAIProvider(env.get("OPENAI_API_KEY") or None, env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    raise ValueError(f"unknown provider prefix {prefix!r}")


def ember_var(label: str) -> str:
    return "EMBER_URL_" + "".join(c if c.isascii() and c.isalnum() else "_" for c in label).upper()


def ember_url(label: str, env: dict[str, str]) -> str:
    """`ember:fp32` looks for EMBER_URL_FP32 first, so one run can compare two servers; then EMBER_BASE_URL."""
    var = ember_var(label)
    return env.get(var) or env.get("EMBER_BASE_URL") or "http://127.0.0.1:8080"


class PrefixRouter:
    """Routes 'fake'-style exact names to registered providers and 'anthropic:x' /
    'openai:x' / 'ember:x' to real ones, built on first use. `run` resolves every model up front,
    so a missing key stops the run before any call (even one that would be all cache
    hits). The prefix is stripped before the request is sent."""

    def __init__(self, exact: dict[str, Provider], env: dict[str, str] | None = None):
        self.exact = exact
        self.env = env
        self._real: dict[str, Provider] = {}
        self._vars: dict[str, str] = {}

    def resolve(self, model: str) -> tuple[Provider, str]:
        """Return (provider, model name to send). Raises ValueError if unavailable."""
        if model in self.exact:
            return self.exact[model], model
        sp = split_model(model)
        if sp is None:
            raise ValueError(f"unknown model {model!r}: use {', '.join(sorted(self.exact))}, or anthropic:<model> / openai:<model> / ember:<label>")
        key = model if sp[0] == "ember" else sp[0]  # each ember label may be a different server
        if key not in self._real:
            if sp[0] == "ember":
                var = ember_var(sp[1])
                clash = self._vars.setdefault(var, sp[1])
                if clash != sp[1]:
                    raise ValueError(f"ember labels {clash!r} and {sp[1]!r} both map to {var}; rename one so they can be different servers")
                env = os.environ if self.env is None else self.env
                self._real[key] = EmberProvider(ember_url(sp[1], env))
            else:
                self._real[key] = make_provider(sp[0], self.env)
        return self._real[key], sp[1]

    async def complete(self, request: Request) -> Response:
        try:
            provider, name = self.resolve(request.model)
        except ValueError as e:
            raise ProviderError(str(e)) from None
        if name != request.model:
            from dataclasses import replace
            request = replace(request, model=name)
        return await provider.complete(request)
