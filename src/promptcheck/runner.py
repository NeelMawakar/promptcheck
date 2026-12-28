"""Async runner: executes every (case, repeat) with limits on concurrency,
retries with exponential backoff, and a timeout per attempt."""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from .cases import Suite
from .providers import Provider, ProviderError, Request, Response


MAX_BACKOFF = 300.0  # seconds; also keeps 2**n from overflowing with huge --retries


class _AttemptTimeout(Exception):
    pass


async def _call(provider: Provider, request: Request, timeout: float):
    """Call the provider with a deadline. Unlike asyncio.wait_for, a TimeoutError
    raised by the provider itself is not mistaken for our deadline."""
    task = asyncio.ensure_future(provider.complete(request))
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except BaseException:  # outer cancellation: do not leave the call running
        task.cancel()
        raise
    if not done:
        task.cancel()
        raise _AttemptTimeout
    return task.result()


@dataclass(frozen=True)
class RunResult:
    case_id: str
    repeat: int  # 0-based index among the case's repeats
    output: str | None
    error: str | None
    attempts: int
    seconds: float  # wall time from first attempt starting to finish; includes waiting for a slot and backoff
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class RunConfig:
    concurrency: int = 4
    retries: int = 2  # extra attempts after the first
    timeout: float = 30.0  # seconds per attempt
    backoff: float = 0.5  # delay before retry n is backoff * 2**(n-1), capped at MAX_BACKOFF

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.retries < 0:
            raise ValueError("retries cannot be negative")
        if not (math.isfinite(self.timeout) and math.isfinite(self.backoff)):
            raise ValueError("timeout and backoff must be finite numbers")
        if self.timeout <= 0 or self.backoff < 0:
            raise ValueError("timeout must be positive and backoff non-negative")


async def complete_with_retries(
    provider: Provider,
    request: Request,
    config: RunConfig,
    gate: asyncio.Semaphore,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[Response | None, str | None, int]:
    """Call the provider under the retry rules. Returns (response, error, attempts);
    exactly one of response and error is set. Shared by runs and the LLM judge."""
    last_error = "unknown error"
    retry_after = None
    for attempt in range(1, config.retries + 2):
        try:
            # The slot is held only while calling, not while backing off,
            # so a flaky job does not starve healthy ones.
            async with gate:
                return await _call(provider, request, config.timeout), None, attempt
        except _AttemptTimeout:
            last_error, retryable, retry_after = f"timed out after {config.timeout}s", True, None
        except ProviderError as e:
            last_error, retryable, retry_after = str(e), e.retryable, e.retry_after
        except Exception as e:  # a provider bug must not kill the run
            last_error, retryable, retry_after = f"{type(e).__name__}: {e}", False, None
        if not retryable or attempt > config.retries:
            break
        # A server's Retry-After is a floor on our own backoff, never shorter.
        await sleep(min(max(config.backoff * 2 ** min(attempt - 1, 30), retry_after or 0.0), MAX_BACKOFF))
    return None, last_error, attempt


async def run_suite(
    suite: Suite,
    provider: Provider,
    config: RunConfig = RunConfig(),
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> list[RunResult]:
    """Run the whole suite. Results come back in case order, then repeat order,
    regardless of which finished first. A failed job becomes a RunResult with
    `error` set; it never aborts the others."""
    gate = asyncio.Semaphore(config.concurrency)

    async def job(case, repeat: int) -> RunResult:
        request = Request(
            model=suite.model,
            prompt=case.render(suite.prompt),
            system=case.render(suite.system) if suite.system else None,
            params=dict(suite.params),
            sample=repeat,
        )
        start = time.monotonic()
        resp, error, attempts = await complete_with_retries(provider, request, config, gate, sleep)
        seconds = time.monotonic() - start
        if resp is None:
            return RunResult(case.id, repeat, None, error, attempts, seconds)
        return RunResult(case.id, repeat, resp.text, None, attempts, seconds,
                         resp.input_tokens, resp.output_tokens, resp.cached)

    jobs = [job(c, r) for c in suite.cases for r in range(c.repeat)]
    return list(await asyncio.gather(*jobs))
