"""Deadline, per-call in-flight registry, GPU semaphore and optional TTL result cache."""
import asyncio
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional, Tuple

from . import errors


class Deadline:
    def __init__(self, seconds: float):
        self._end = time.monotonic() + seconds
        self.total = seconds

    @property
    def remaining(self) -> float:
        return self._end - time.monotonic()

    @property
    def elapsed(self) -> float:
        return self.total - self.remaining

    def check(self) -> None:
        if self.remaining <= 0:
            raise errors.deadline_exceeded()


_in_flight: set = set()
_semaphore: Optional[asyncio.Semaphore] = None
_sem_size = 0


def in_flight_count() -> int:
    return len(_in_flight)


@contextmanager
def claim(call_id):
    if call_id in _in_flight:
        raise errors.busy(call_id)
    _in_flight.add(call_id)
    try:
        yield
    finally:
        _in_flight.discard(call_id)


def _sem(size: int) -> asyncio.Semaphore:
    global _semaphore, _sem_size
    if _semaphore is None or _sem_size != size:
        _semaphore, _sem_size = asyncio.Semaphore(size), size
    return _semaphore


class gpu_slot:
    """async with gpu_slot(size, deadline, min_budget): waits for the GPU, gives up with 503 when budget runs low."""

    def __init__(self, size: int, deadline: Deadline, min_budget: float):
        self.sem, self.deadline, self.min_budget = _sem(size), deadline, min_budget
        self._held = False

    async def __aenter__(self):
        wait = self.deadline.remaining - self.min_budget
        if wait <= 0:
            raise errors.queue_full()
        try:
            await asyncio.wait_for(self.sem.acquire(), timeout=wait)
        except asyncio.TimeoutError:
            raise errors.queue_full()
        self._held = True
        return self

    async def __aexit__(self, *exc):
        if self._held:
            self.sem.release()


_cache: Dict[Tuple[str, str], Tuple[float, Any]] = {}


def cache_get(key: Tuple[str, str], ttl: int):
    if ttl <= 0:
        return None
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < ttl:
        return hit[1]
    _cache.pop(key, None)
    return None


def cache_put(key: Tuple[str, str], value: Any, ttl: int) -> None:
    if ttl > 0:
        now = time.monotonic()
        for k in [k for k, v in _cache.items() if now - v[0] >= ttl]:
            _cache.pop(k, None)
        _cache[key] = (now, value)
