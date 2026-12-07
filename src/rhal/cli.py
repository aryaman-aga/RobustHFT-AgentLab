"""Shared command-line helpers for the scripts in scripts/ (argument parser, overrides, repository root).

ROOT is the repository root. It is found from this file's location, which works because `make install`
installs rhal in editable mode (pip install -e .), so this file stays inside the checkout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # src/rhal/cli.py -> repository root


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--seeds", type=int, default=None, help="override experiment.n_seeds")
    p.add_argument("--out", default=None, help="override output_dir")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted config override, e.g. --set grounding.strength=0.5",
    )
    return p


def parse_overrides(pairs: list[str]) -> dict:
    import yaml

    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def require_results(root: Path) -> None:
    """Stop before a generator replaces committed artifacts (paper tables and figures, frontend/data.js)
    with empty ones: a fresh clone has no outputs/ until the experiments are run."""
    if not (Path(root) / "pipeline" / "pipeline_runs.csv").exists():
        raise SystemExit(
            f"No experiment results in {root}/ yet: run `make pipeline` first (plus `make ablation price-impact` "
            "for the full paper).\nThe paper's tables and figures and frontend/data.js are already generated and "
            "committed; running this without results would replace them with empty ones."
        )
