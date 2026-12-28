"""Model providers behind one small interface, plus an offline fake.

A provider turns a Request into a Response. Real providers belong in later
roadmap items; the fake keeps tests and demos free of network and keys.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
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

    def __init__(self, message: str, retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        # Seconds the server asked us to wait (Retry-After); the runner waits at least this long.
        self.retry_after = retry_after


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
      fake_rules:    list of {when: regex, reply: text}; the first rule whose regex
                     is found in the prompt (via re.search) answers, otherwise the
                     default echo. This is a scripted stand-in for a model, used by
                     the worked example; it does not read or understand anything.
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
                for rule in request.params.get("fake_rules", ()):
                    if re.search(rule["when"], request.prompt):
                        text = rule["reply"]
                        break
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



class RoutingProvider:
    """Sends each request to the provider registered for its model name."""

    def __init__(self, routes: dict[str, Provider]):
        self.routes = routes

    async def complete(self, request: Request) -> Response:
        try:
            provider = self.routes[request.model]
        except KeyError:
            raise ProviderError(f"no provider for model {request.model!r}") from None
        return await provider.complete(request)


_WORD = re.compile(r"[a-z0-9]{4,}")


class FakeJudge:
    """Offline stand-in for a judge model: scores the share of the rubric's
    keywords (words of 4+ letters or digits) that appear in the answer.

    It is a keyword heuristic, so it is fooled by negation ("no refunds") and
    paraphrase. That is deliberate: it gives tests and demos a deterministic
    judge that is wrong in realistic ways, which the agreement command can
    measure. It says nothing about how a real model judge would do.
    """

    async def complete(self, request: Request) -> Response:
        from .judge import parse_judge_prompt  # local import: judge imports this module

        rubric, answer = parse_judge_prompt(request.prompt)
        keywords = set(_WORD.findall(rubric.lower()))
        have = set(_WORD.findall(answer.lower()))
        score = len(keywords & have) / len(keywords) if keywords else 0.0
        text = json.dumps({"score": round(score, 3), "reason": f"{len(keywords & have)} of {len(keywords)} rubric keywords present"})
        return Response(text, count_tokens(request.prompt), count_tokens(text))
