"""rhal.parallel.map_seeds: results come back in item order on one or several processes.

The experiment scripts rely on this to write tables identical to a single-core run (checked on the
pipeline, every ablation group and the price-impact test when --workers was added)."""

from __future__ import annotations

import math

from rhal.parallel import map_seeds


def test_map_seeds_keeps_item_order():
    items = [7, 3, 9, 1, 5]
    expect = [math.factorial(i) for i in items]
    assert map_seeds(math.factorial, items, 1, "serial") == expect
    assert map_seeds(math.factorial, items, 3, "parallel") == expect
