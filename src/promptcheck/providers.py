"""Model providers behind one small interface, plus an offline fake.

A provider turns a Request into a Response. Real providers belong in later
roadmap items; the fake keeps tests and demos free of network and keys.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class Request:
    model: str
    prompt: str
    system: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # Which repeat of a case this is. Part of the cache key so that repeats of
    # one case are separate samples instead of one cached answer served N times.
    sample: int = 0


@dataclass(frozen=True)
class Response:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False  # served from the cache, so it cost nothing this run


class ProviderError(Exception):
    """A provider failure. `retryable` says whether trying again can help
    (rate limits, overload) or not (bad request, auth)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


class Provider(Protocol):
    async def complete(self, request: Request) -> Response: ...


def count_tokens(text: str) -> int:
    """Crude token estimate for the fake provider: whitespace-separated words."""
    return len(text.split())


class FakeProvider:
    """Deterministic offline provider.

    By default it replies "echo: <prompt>". Request params can steer it:
      fake_response: text to return instead
      fake_latency:  seconds to wait before answering
    `responder` replaces the default behaviour entirely. `failures` is a list of
    exceptions raised, one per call, before the provider starts succeeding;
    tests use it to exercise retries.
    """

    def __init__(
        self,
        responder: Callable[[Request], str] | None = None,
        failures: list[Exception] | None = None,
    ):
        self.responder = responder
        self.failures = list(failures or [])
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def complete(self, request: Request) -> Response:
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(float(request.params.get("fake_latency", 0)))
            if self.failures:
                raise self.failures.pop(0)
            if self.responder:
                text = self.responder(request)
            else:
                text = request.params.get("fake_response", f"echo: {request.prompt}")
            return Response(
                text=text,
                input_tokens=count_tokens((request.system or "") + " " + request.prompt),
                output_tokens=count_tokens(text),
            )
        finally:
            self.in_flight -= 1


def request_fingerprint(request: Request) -> str:
    """Stable hash of everything that affects a response (the cache key)."""
    blob = json.dumps(
        [request.model, request.system, request.prompt, request.params, request.sample], sort_keys=True, default=str
    )
    return hashlib.sha256(blob.encode()).hexdigest()

