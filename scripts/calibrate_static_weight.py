#!/usr/bin/env python
"""Cost-matched static text weight: the fair baseline for grounding (review Major 3).

Grounding is an *adaptive* text weight, lam*(1 - kappa*|d|/2) <= lam, so it reads less text than the
ungrounded agent and also earns less clean return. A static agent that simply trusts text less
(kappa = 0, the same market evidence and retrieval hint as grounding, a fixed smaller lam) is the
obvious alternative. To compare the two fairly, this script finds the static lam whose clean return
equals grounding's.

It uses HELD-OUT markets (seeds cfg.seed + 1000 + i) that no experiment evaluates, so the matched
weight is not fitted to the seeds the paper reports. For every seed it runs the clean grounded agent
and clean static agents on a grid of lam, computes the paired mean difference in clean return
(static - grounded), and interpolates linearly where it crosses zero. If there are several crossings,
it keeps the one closest to grounding's own mean effective text weight; if there is none, the grid
point with the smallest gap (flagged).

    .venv/bin/python scripts/calibrate_static_weight.py --seeds 50 --workers 6
    .venv/bin/python scripts/calibrate_static_weight.py --seeds 50 --workers 6 --set data.rho_same_day=0.5 --tag timing

Writes <output_dir>/calibration/static_weight_<tag>.json and prints the line for configs/ablation.yaml.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
from _common import base_parser, parse_overrides
from _parallel import default_workers, map_seeds

from rhal.config import load_config
from rhal.evaluation.experiment import RunSpec, Simulation, prepare_dataset, train_detector
from rhal.misgen import DetectabilityModel
from rhal.utils.io import ensure_dir

HELD_OUT = 1000  # offset of the calibration seeds from the evaluation seeds (cfg.seed + i, i < 100)
GRID = [round(0.10 + 0.05 * k, 2) for k in range(14)]  # 0.10 ... 0.75
KEEP = ("CR", "exposure_mean", "hold_rate", "text_weight_eff")

_DETECTORS: dict[str, DetectabilityModel] = {}


def static_overrides(lam: float) -> dict:
    """Static fusion with the grounded agent's evidence and retrieval hint: only the weighting differs."""
    return {"grounding.strength": 0.0, "agent.text_weight": lam}


def run_seed(i: int, *, cfg, det_path: str, grid: list[float]) -> dict:
    """Clean grounded agent and clean static agents on held-out seed cfg.seed + HELD_OUT + i."""
    if det_path not in _DETECTORS:
        _DETECTORS[det_path] = DetectabilityModel.load(det_path)
    seed = cfg.seed + HELD_OUT + i
    sim = Simulation(cfg, prepare_dataset(cfg, seed), _DETECTORS[det_path], seed)
    out = {"seed": seed}
    m = sim.run(RunSpec("clean__grounded", "none", True, False, True)).metrics
    out["grounded"] = {k: m.get(k) for k in KEEP}
    for lam in grid:
        m = sim.run(RunSpec(f"clean__lam{lam}", "none", True, False, True, static_overrides(lam))).metrics
        out[str(lam)] = {k: m.get(k) for k in KEEP}
    return out


def crossings(grid: list[float], diff: list[float]) -> list[float]:
    """Values of lam where the mean difference changes sign, by linear interpolation between grid points."""
    out = []
    for k in range(len(grid)):
        if diff[k] == 0:
            out.append(grid[k])
        elif k + 1 < len(grid) and diff[k] * diff[k + 1] < 0:
            out.append(grid[k] + (grid[k + 1] - grid[k]) * diff[k] / (diff[k] - diff[k + 1]))
    return out


def summarise(per_seed: list[dict], grid: list[float], tag: str) -> dict:
    cr_g = np.array([r["grounded"]["CR"] for r in per_seed])
    w_g = [r["grounded"]["text_weight_eff"] for r in per_seed if r["grounded"]["text_weight_eff"] is not None]
    diffs = {lam: np.array([r[str(lam)]["CR"] for r in per_seed]) - cr_g for lam in grid}
    mean = [float(diffs[lam].mean()) for lam in grid]
    se = [float(diffs[lam].std(ddof=1) / np.sqrt(len(cr_g))) for lam in grid]
    cross = crossings(grid, mean)
    w_ref = float(np.mean(w_g)) if w_g else float("nan")
    if cross:
        chosen = min(cross, key=lambda x: abs(x - w_ref)) if len(cross) > 1 else cross[0]
        rule = "zero crossing" + (" closest to grounding's mean effective text weight" if len(cross) > 1 else "")
    else:
        chosen = grid[int(np.argmin(np.abs(mean)))]
        rule = "NO zero crossing on the grid: grid point with the smallest gap (inspect before using)"
    return {
        "tag": tag,
        "seeds": [r["seed"] for r in per_seed],
        "grid": grid,
        "cr_grounded_mean": float(cr_g.mean()),
        "cr_static_mean": {str(lam): float(np.mean([r[str(lam)]["CR"] for r in per_seed])) for lam in grid},
        "diff_mean": mean,
        "diff_se": se,
        "exposure_mean": {str(lam): float(np.mean([r[str(lam)]["exposure_mean"] for r in per_seed])) for lam in grid},
        "exposure_grounded": float(np.mean([r["grounded"]["exposure_mean"] for r in per_seed])),
        "text_weight_eff_grounded": w_ref,
        "crossings": cross,
        "chosen": round(float(chosen), 2),
        "rule": rule,
    }


def main() -> None:
    p = base_parser("Calibrate the cost-matched static text weight on held-out seeds")
    p.add_argument("--tag", default="default", help="name of this simulated world (output file suffix)")
    p.add_argument("--workers", type=int, default=1, help=f"CPU processes, one seed each (e.g. {default_workers()})")
    a = p.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set)).with_overrides({"experiment.counterfactual_asr": False})
    if a.out:
        cfg = cfg.with_overrides({"output_dir": a.out})
    n = a.seeds or 50
    det_path = Path(cfg.output_dir) / "models" / "detector.pkl"
    if not det_path.exists():
        train_detector(cfg, cfg.seed).save(det_path)
    run = partial(run_seed, cfg=cfg, det_path=str(det_path), grid=GRID)
    per_seed = map_seeds(run, range(n), a.workers, f"calibration ({a.tag})")
    res = summarise(per_seed, GRID, a.tag)
    out = ensure_dir(Path(cfg.output_dir) / "calibration") / f"static_weight_{a.tag}.json"
    out.write_text(json.dumps({**res, "per_seed": per_seed}, indent=1))
    print(
        f"\nclean CR, grounded: {100 * res['cr_grounded_mean']:+.2f}%  (mean eff. text weight {res['text_weight_eff_grounded']:.3f})"
    )
    for lam, d, s in zip(GRID, res["diff_mean"], res["diff_se"]):
        print(f"  lam={lam:.2f}: static - grounded = {100 * d:+.2f} pp (SE {100 * s:.2f})")
    print(f"crossings: {[round(x, 3) for x in res['crossings']]} -> lam = {res['chosen']} ({res['rule']})")
    print(f"wrote {out}")
    print(f"\nconfigs/ablation.yaml: agent.text_weight: {res['chosen']}")


if __name__ == "__main__":
    main()
