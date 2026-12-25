"""Process-pool patterns shared by the pipelines.

* :func:`bounded_map` keeps only a few tasks in flight, so memory stays flat however many
  tasks there are.
* :func:`run_days` is a driver for long runs: input for the next days is prepared in the
  background while the current one computes, failures are retried, and a pool killed by the
  operating system is replaced.

Functions passed to either must be importable (defined at module level), and scripts need the
usual ``if __name__ == "__main__":`` guard, because workers start as fresh processes.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext
from typing import Callable, Iterable, Iterator

from . import config

__all__ = ["bounded_map", "process_pool", "run_days"]

log = logging.getLogger(__name__)


def new_pool(workers: int | None = None) -> ProcessPoolExecutor:
    """A process pool that is safe to create while threads are running.

    Plain ``fork`` can deadlock children of a threaded process, so this uses ``forkserver``
    where it exists and ``spawn`` elsewhere.
    """
    method = "forkserver" if sys.platform.startswith("linux") else "spawn"
    return ProcessPoolExecutor(config.max_workers(workers), mp_context=mp.get_context(method))


@contextmanager
def process_pool(workers: int | None = None):
    """``with process_pool(8) as pool:`` -- cancels queued work if the block raises."""
    pool = new_pool(workers)
    try:
        yield pool
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()


def _progress(iterator, total, label):
    if not label:
        return iterator
    from tqdm import tqdm
    return tqdm(iterator, total=total, desc=label)


def bounded_map(fn: Callable, tasks: Iterable, *, workers: int | None = None, pool=None,
                window: int | None = None, ordered: bool = False, total: int | None = None,
                progress: str | None = None) -> Iterator:
    """Yield ``fn(task)`` for each task, computed in parallel with a bounded queue.

    ``tasks`` can be a generator: it is only advanced as results come back. ``workers=1``
    without a ``pool`` runs everything in this process, which is handy for debugging.
    Results come in completion order unless ``ordered``.
    """
    if pool is None and config.max_workers(workers) == 1:
        yield from _progress(map(fn, tasks), total, progress)
        return
    with (nullcontext(pool) if pool is not None else process_pool(workers)) as executor:
        limit = window or 4 * getattr(executor, "_max_workers", config.max_workers(workers))
        run = _run_ordered if ordered else _run_unordered
        yield from _progress(run(executor, fn, iter(tasks), limit), total, progress)


def _run_ordered(executor, fn, tasks, limit):
    queue = deque()
    try:
        for task in tasks:
            queue.append(executor.submit(fn, task))
            if len(queue) >= limit:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()
    finally:
        for future in queue:
            future.cancel()


def _run_unordered(executor, fn, tasks, limit):
    pending = set()
    try:
        for task in tasks:
            pending.add(executor.submit(fn, task))
            if len(pending) >= limit:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
    finally:
        for future in pending:
            future.cancel()


class _Prefetch:
    """``load(day)`` running in a background thread."""

    def __init__(self, load, day):
        self.value = self.error = None
        self._thread = threading.Thread(target=self._run, args=(load, day), daemon=True)
        self._thread.start()

    def _run(self, load, day):
        try:
            self.value = load(day)
        except Exception as exc:  # noqa: BLE001 -- reported by get()
            self.error = exc

    def get(self):
        self._thread.join()
        if self.error is not None:
            raise self.error
        value, self.value = self.value, None
        return value


def run_days(days: Iterable, load: Callable, compute: Callable, *, workers: int | None = None,
             prefetch: int = 2, attempts: int = 3, on_retry: Callable | None = None) -> list:
    """Run ``compute(day, load(day), pool)`` for every day and return the days that failed.

    Parameters
    ----------
    load
        Downloads and decodes a day. Up to ``prefetch`` days are loaded ahead, in threads.
    compute
        Computes a day with the given process pool and writes its output.
    attempts
        Tries per day. A failed day goes to the back of the queue, so a server that is
        briefly down gets time to recover.
    on_retry
        Called as ``on_retry(day, attempt)`` before a day is queued again, for example to
        delete a corrupt download.
    """
    queue = deque(days)
    loading: dict = {}
    tries: dict = {}
    failed = []
    pool = new_pool(workers)
    try:
        while queue:
            for day in list(queue)[:max(1, prefetch)]:
                if day not in loading:
                    loading[day] = _Prefetch(load, day)
            day = queue.popleft()
            start = time.time()
            try:
                compute(day, loading.pop(day).get(), pool)
                log.info("%s done in %.0f s", day, time.time() - start)
                continue
            except BrokenProcessPool:
                why = "a worker process died (often: out of memory); pool restarted"
                pool.shutdown(wait=False, cancel_futures=True)
                pool = new_pool(workers)
            except Exception as exc:  # noqa: BLE001 -- one bad day must not end a long run
                why = f"{type(exc).__name__}: {exc}"
                log.debug("%s", traceback.format_exc())
            tries[day] = tries.get(day, 0) + 1
            if tries[day] < attempts:
                log.warning("%s failed (%s); will retry", day, why)
                if on_retry:
                    on_retry(day, tries[day])
                queue.append(day)
            else:
                log.error("%s failed %d times (%s)", day, attempts, why)
                failed.append(day)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return failed
