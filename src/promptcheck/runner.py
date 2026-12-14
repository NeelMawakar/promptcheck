"""Async runner: executes every (case, repeat) with limits on concurrency,
retries with exponential backoff, and a timeout per attempt."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from .cases import Suite
from .providers import Provider, ProviderError, Request


@dataclass(frozen=True)
class RunResult:
    case_id: str
    repeat: int  # 0-based index among the case's repeats
    output: str | None
    error: str | None
    attempts: int
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class RunConfig:
    concurrency: int = 4
    retries: int = 2  # extra attempts after the first
    timeout: float = 30.0  # seconds per attempt
    backoff: float = 0.5  # delay before retry n is backoff * 2**n

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.retries < 0:
            raise ValueError("retries cannot be negative")
        if self.timeout <= 0 or self.backoff < 0:
            raise ValueError("timeout must be positive and backoff non-negative")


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
            params=suite.params,
        )
        start = time.monotonic()
        last_error = "unknown error"
        for attempt in range(1, config.retries + 2):
            try:
                # The slot is held only while calling, not while backing off,
                # so a flaky job does not starve healthy ones.
                async with gate:
                    resp = await asyncio.wait_for(provider.complete(request), config.timeout)
                return RunResult(case.id, repeat, resp.text, None, attempt,
                                 time.monotonic() - start, resp.input_tokens, resp.output_tokens)
            except asyncio.TimeoutError:
                last_error, retryable = f"timed out after {config.timeout}s", True
            except ProviderError as e:
                last_error, retryable = str(e), e.retryable
            except Exception as e:  # a provider bug must not kill the run
                last_error, retryable = f"{type(e).__name__}: {e}", False
            if not retryable or attempt > config.retries:
                break
            await sleep(config.backoff * 2 ** (attempt - 1))
        return RunResult(case.id, repeat, None, last_error, attempt, time.monotonic() - start)

    jobs = [job(c, r) for c in suite.cases for r in range(c.repeat)]
    return list(await asyncio.gather(*jobs))
