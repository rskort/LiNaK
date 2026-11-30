"""Bounded, allocation-aware computation stages; no plotting or I/O dependencies.

Automatic policies balance CPU availability, task size and working memory.
Explicit thread limits remain available for callers that need them.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, TimeoutError, Future
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from functools import wraps
from itertools import islice
import logging
import multiprocessing
import os
from time import perf_counter
from typing import TypeVar

from .cancellation import check_cancelled
from .runtime_resources import MIB, detect_cpu_count, resolve_resource_policy, resolve_worker_count

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")

# (automatic worker ceiling, logical tasks per worker). Frame stages already
# batch multiple frames per task; leave enough work to amortize pool overhead.
AUTO_POLICIES = {
    "surface.frames": (4, 4),
    "density.selection": (4, 8),
    "density.frames": (4, 8),
    "orientation.frames": (4, 8),
    "orientation.bins": (4, 8),
    "coordination.distances": (8, 4),
    "coordination.entities": (4, 8),
    "rdf.distances": (4, 2),
    "rdf.entities": (4, 8),
    "potential.files": (4, 1),
    "position.nearest": (8, 4096),
    "temperature.velocities": (4, 4),
}


@dataclass
class Execution:
    threads: int | None = None
    memory_budget_mib: float | None = None
    nearest_decisions: dict[int, int] = field(default_factory=dict)


_EXECUTION: ContextVar[Execution | None] = ContextVar("linak_execution", default=None)
_IN_WORKER: ContextVar[bool] = ContextVar("linak_in_worker", default=False)


def current_execution() -> Execution | None:
    return _EXECUTION.get()


def in_worker() -> bool:
    return _IN_WORKER.get()


@contextmanager
def native_thread_limit():
    """One scope around outer work; never race process-global limits per task."""
    if os.getenv("LINAK_DISABLE_THREAD_CAP", "").strip().lower() in {"1", "true", "yes", "on"}:
        yield
        return
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        yield


@contextmanager
def computation(threads: int | None = None, memory_budget_mib: float | None = None):
    if threads is not None and threads < 1:
        raise ValueError("threads must be >= 1.")
    execution = Execution(threads, memory_budget_mib)
    token = _EXECUTION.set(execution)
    try:
        with native_thread_limit():
            yield execution
    finally:
        _EXECUTION.reset(token)


def analysis_execution(function):
    """Select resources automatically for Python calls and inherit the CLI scope."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        existing = current_execution()
        explicit = "threads" in kwargs or "memory_budget_mib" in kwargs
        threads = kwargs.get("threads", existing.threads if existing else None)
        memory = kwargs.get("memory_budget_mib", existing.memory_budget_mib if existing else None)
        if existing is not None and not explicit:
            return function(*args, **kwargs)
        with computation(threads, memory):
            return function(*args, **kwargs)

    return wrapped


def stage_workers(
    stage: str,
    tasks: int,
    *,
    bytes_per_task: int = 8 * MIB,
    memory_budget_mib: float | None = None,
    requested_threads: int | None = None,
    use_requested: bool = False,
    serial_reason: str | None = None,
) -> int:
    execution = current_execution()
    requested = execution.threads if execution else None
    if use_requested:
        requested = requested_threads
    ceiling, minimum = AUTO_POLICIES[stage]
    if _IN_WORKER.get():
        return 1
    memory = memory_budget_mib
    if memory is None and execution:
        memory = execution.memory_budget_mib
    policy = resolve_resource_policy(memory)
    # At most two pending tasks per worker; reserve half the incremental budget
    # for coordinator accumulation and readers. Existing resident inputs are not
    # duplicated by the threaded backends.
    per_worker = max(MIB, 4 * int(bytes_per_task))
    workers = resolve_worker_count(
        task_count=tasks,
        estimated_bytes_per_worker=per_worker,
        requested_threads=requested,
        policy=policy,
        logger=LOGGER,
        context=stage,
    )
    if requested is None:
        workers = min(workers, ceiling, max(1, tasks // minimum))
    if serial_reason is not None:
        workers = 1
    LOGGER.debug(
        "%s: %d worker(s), %d CPU(s) available; %s.",
        stage,
        workers,
        detect_cpu_count(),
        serial_reason or ("automatic" if requested is None else "explicit limit"),
    )
    return workers


def batches(values: Iterable[T], size: int) -> Iterator[list[T]]:
    iterator = iter(values)
    while chunk := list(islice(iterator, max(1, size))):
        check_cancelled()
        yield chunk


def frame_batch_size(bytes_per_frame: int, maximum: int = 16) -> int:
    """Keep each staged batch below one eighth of the incremental budget."""
    execution = current_execution()
    policy = resolve_resource_policy(execution.memory_budget_mib if execution else None)
    return max(1, min(maximum, policy.memory_budget_bytes // max(1, 8 * bytes_per_frame)))


def _initialize_worker() -> None:
    _IN_WORKER.set(True)
    if os.getenv("LINAK_DISABLE_THREAD_CAP", "").strip().lower() not in {"1", "true", "yes", "on"}:
        from threadpoolctl import threadpool_limits

        # Also set thread-local OpenMP limits in each executor thread.
        threadpool_limits(limits=1)


def _thread_call(context, function, argument):
    def run():
        token = _IN_WORKER.set(True)
        try:
            check_cancelled()
            return function(argument)
        finally:
            _IN_WORKER.reset(token)

    return context.run(run)


def bounded_map(
    function: Callable[[T], R],
    values: Iterable[T],
    *,
    workers: int,
    processes: bool = False,
    initializer=None,
    initargs=(),
    stage: str | None = None,
) -> Iterator[R]:
    """Ordered map with backpressure, prefetch and cooperative cancellation.

    Only the coordinator advances the input iterator (including HDF5 readers).
    At most two tasks per worker are submitted; results are consumed in order.
    """
    started = perf_counter()
    if workers <= 1:
        for value in values:
            check_cancelled()
            yield function(value)
        return
    executor_type = ProcessPoolExecutor if processes else ThreadPoolExecutor
    options = dict(
        max_workers=workers, initializer=initializer or _initialize_worker, initargs=initargs
    )
    if processes:
        options["mp_context"] = multiprocessing.get_context("spawn")
    iterator = iter(values)
    pending: deque[Future[R]] = deque()
    limits = native_thread_limit()
    limits.__enter__()
    try:
        pool = executor_type(**options)
    except BaseException:
        limits.__exit__(None, None, None)
        raise
    try:

        def submit(value):
            if processes:
                return pool.submit(function, value)
            return pool.submit(_thread_call, copy_context(), function, value)

        for value in islice(iterator, workers * 2):
            check_cancelled()
            pending.append(submit(value))
        while pending:
            check_cancelled()
            future = pending.popleft()
            while True:
                try:
                    result = future.result(timeout=0.1)
                    break
                except TimeoutError:
                    if future.done():
                        raise
                    check_cancelled()
            yield result
            check_cancelled()
            try:
                value = next(iterator)
            except StopIteration:
                continue
            pending.append(submit(value))
    finally:
        try:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
        finally:
            limits.__exit__(None, None, None)
        LOGGER.debug(
            "%s: %.3f s, %d workers, %s.",
            stage or "Parallel map",
            perf_counter() - started,
            workers,
            "processes" if processes else "threads",
        )
