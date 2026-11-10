"""scripts/_parallel.map_seeds: results come back in item order on one or several processes.

The experiment scripts rely on this to write tables identical to a single-core run (checked on the
pipeline, every ablation group and the price-impact test when --workers was added)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _parallel import map_seeds  # noqa: E402


def test_map_seeds_keeps_item_order():
    items = [7, 3, 9, 1, 5]
    expect = [math.factorial(i) for i in items]
    assert map_seeds(math.factorial, items, 1, "serial") == expect
    assert map_seeds(math.factorial, items, 3, "parallel") == expect
