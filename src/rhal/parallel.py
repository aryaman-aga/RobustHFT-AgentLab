"""Run one function per seed on several CPU cores, with a progress bar.

Each seed is an independent simulated market, so seeds can run in separate processes. Results
come back in seed order whatever order the workers finish in, so every table is identical to a
single-core run (verified on every script; tests/test_parallel.py checks the ordering). Each worker is a separate Python process
with its own memory (roughly 0.3-0.6 GB here); keep workers well below the machine's RAM in GB.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Callable, Iterable, TypeVar

from tqdm import tqdm

T = TypeVar("T")


def default_workers() -> int:
    """All cores but two (one for the system, one for the main process); at least 1, at most 6."""
    return max(1, min(6, (os.cpu_count() or 2) - 2))


def map_seeds(fn: Callable[[int], T], items: Iterable[int], workers: int, desc: str) -> list[T]:
    """``[fn(i) for i in items]`` on ``workers`` processes, in item order, with a tqdm bar on stderr.

    ``fn`` must be picklable: a module-level function, or ``functools.partial`` of one.
    """
    items = list(items)
    bar = tqdm(total=len(items), desc=desc, unit="seed", dynamic_ncols=True)
    try:
        if workers <= 1:
            out = []
            for i in items:
                out.append(fn(i))
                bar.update()
            return out
        results: dict[int, T] = {}
        # "spawn" gives each worker a clean interpreter (the macOS default; safe with numpy/sklearn)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            futures = {ex.submit(fn, i): k for k, i in enumerate(items)}
            for f in as_completed(futures):
                results[futures[f]] = f.result()  # re-raises a worker's exception here
                bar.update()
        return [results[k] for k in range(len(items))]
    finally:
        bar.close()
