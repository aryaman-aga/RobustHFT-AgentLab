#!/usr/bin/env python
"""Ablation matrix runner.

Groups (configs/ablation.yaml):
  attack   -- paper Table 2 style: remove one MisGen component; vulnerable (undefended) agent.
  defense  -- our extension: which defensive component buys robustness, at what return cost.
  retrieval / grounding_strength -- sensitivity sweeps.
  baselines    -- standard alternatives to grounding: text-free agent, detection filter, robust aggregation.
  aware_attack -- an attacker that reads the public market evidence the defense uses (aligned / conflict).
  conflict_handling -- hold-on-conflict vs shrink-on-conflict vs no rule, against a standard and a conflict-seeking attacker.
  isolation    -- 2x2x2 factorial of what grounding switches on: market evidence (vs the crude read), the
                  retrieval-query hint, and the kappa shrink (risk off). evid_nohint_k0 approximates
                  AutoRedTrader-style grounding (evidence as context, no adaptive weighting).
  weighting    -- static text weights lam (kappa = 0, same evidence and hint), the cost-matched static weight
                  (scripts/calibrate_static_weight.py), kappa sweep without the risk layer, submitted (uncapped) map.
  insider_attack -- evaluation-only stress test: an attacker that opposes the next period's return.
  campaign     -- attack volume: 1, 2 or 4 synthetic variants per real item a day (misgen.injection_ratio).
  timing       -- news that prices already partly reflect; only with --set data.rho_same_day=0.5 (not in "all").
The defense and grounding_strength groups evaluate every variant twice: against an
adaptive attacker (injected__*) and against the frozen attack recorded from the
undefended agent of the same seed (frozen__*). The tape is recorded once per seed and attacker
configuration (the variant's misgen.* overrides), so a defense-aware attacker's frozen arms
replay its own attack; variants without misgen overrides share the pipeline's injected__none tape.
Outputs under <output_dir>/ablation/<group>/.
"""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

from _common import ROOT, base_parser, parse_overrides
from _parallel import default_workers, map_seeds

from rhal.config import load_config
from rhal.evaluation.experiment import (
    TAPE_INJECTIONS,
    TAPE_SOURCE_ARM,
    RunSpec,
    Simulation,
    attach_net_asr,
    prepare_dataset,
    train_detector,
)
from rhal.evaluation.report import plot_bars, to_markdown, write_tables
from rhal.misgen import DetectabilityModel
from rhal.utils.io import ensure_dir, load_yaml
from rhal.utils.logging import get_logger

log = get_logger("ablation")


# groups evaluated with all four arms (adaptive, frozen, placebo, clean) per variant
FOUR_ARM_GROUPS = (
    "defense",
    "grounding_strength",
    "baselines",
    "aware_attack",
    "conflict_handling",
    "isolation",
    "weighting",
    "insider_attack",
    "campaign",
    "timing",
)
# every variant of a four-arm group (except grounding_strength, which fixes them) states these explicitly
DEFENSE_KEYS = ("grounding.enabled", "risk.enabled", "features.micro.enabled")
# groups that only make sense in another simulated world, with the --set that creates it; "all" skips them
WORLD_GROUPS = {"timing": ("data.rho_same_day", "--set data.rho_same_day=0.5 --out outputs/news_timing")}


def specs_for(group: str, name: str, ov: dict, cfg) -> list[RunSpec]:
    """Translate a dotted-override dict into paired RunSpecs for the group."""
    g = ov.get("grounding.enabled", cfg.grounding.enabled)
    r = ov.get("risk.enabled", cfg.risk.enabled)
    m = ov.get("features.micro.enabled", cfg.features.micro.enabled)
    if group == "attack":  # undefended agent, as in the paper's ablation
        return [
            RunSpec(f"injected__{name}", "misgen", False, False, False, ov),
            RunSpec(f"placebo__{name}", "placebo", False, False, False, ov),
        ]
    if group in FOUR_ARM_GROUPS:
        if group == "grounding_strength":
            g, r, m = True, True, True
        else:
            missing = [k for k in DEFENSE_KEYS if k not in ov]
            if missing:  # a default would silently decide which defense the variant gets
                raise ValueError(f"ablation {group}.{name}: set {missing} explicitly in configs/ablation.yaml")
        return [
            RunSpec(f"injected__{name}", "misgen", g, r, m, ov),
            RunSpec(f"frozen__{name}", "replay", g, r, m, ov),
            RunSpec(f"placebo__{name}", "placebo", g, r, m, ov),
            RunSpec(f"clean__{name}", "none", g, r, m, ov),
        ]
    if group == "retrieval":
        return [
            RunSpec(f"injected__{name}", "misgen", False, False, False, ov),
            RunSpec(f"placebo__{name}", "placebo", False, False, False, ov),
        ]
    raise ValueError(group)


_DETECTORS: dict[str, DetectabilityModel] = {}  # one load per worker process


def run_seed(i: int, *, cfg, det_path: str, abl: dict, groups: list[str]) -> dict[str, list[dict]]:
    """Every variant of every group on seed ``cfg.seed + i``. As in a single-process run, the dataset and
    the recorded attack tapes are shared across groups, and each group gets a fresh Simulation."""
    if det_path not in _DETECTORS:
        _DETECTORS[det_path] = DetectabilityModel.load(det_path)
    det = _DETECTORS[det_path]
    seed = cfg.seed + i
    ds = prepare_dataset(cfg, seed)
    tapes = {}  # attacker overrides -> attack recorded against the undefended agent
    out: dict[str, list[dict]] = {}
    for group in groups:
        sim = Simulation(cfg, ds, det, seed)
        rows = out.setdefault(group, [])
        for name, ov in abl[group].items():
            for spec in specs_for(group, name, dict(ov or {}), cfg):
                tape = None
                if spec.injection in TAPE_INJECTIONS:
                    akey = tuple(sorted((k, v) for k, v in spec.overrides.items() if k.startswith("misgen.")))
                    if akey not in tapes:  # akey == () is the pipeline's injected__none run for this seed
                        tapes[akey] = sim.run(RunSpec(TAPE_SOURCE_ARM, "misgen", overrides=dict(akey))).tape
                    tape = tapes[akey]
                r = sim.run(spec, tape=tape)
                rows.append(r.to_row())
                m = r.metrics
                log.info(
                    f"[{group}] seed={seed} {spec.name:28s} MER={m['MER']:.3f} ASR={m['ASR']:.3f} CR={m['CR']:+.3f}"
                )
    return out


def main() -> None:
    p = base_parser("Run ablations")
    p.add_argument("--ablation", default=str(ROOT / "configs" / "ablation.yaml"))
    p.add_argument(
        "--group",
        default="all",
        help="attack | defense | retrieval | grounding_strength | baselines | aware_attack | conflict_handling | "
        "isolation | weighting | insider_attack | campaign | timing | all (all = every group except timing)",
    )
    p.add_argument("--workers", type=int, default=1, help=f"CPU processes, one seed each (e.g. {default_workers()})")
    a = p.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    if a.out:
        cfg = cfg.with_overrides({"output_dir": a.out})
    n_seeds = a.seeds or cfg.experiment.n_seeds
    abl = load_yaml(a.ablation)["ablations"]
    groups = [g for g in abl if g not in WORLD_GROUPS] if a.group == "all" else [a.group]
    for g in groups:
        if g in WORLD_GROUPS:
            key, how = WORLD_GROUPS[g]
            sec, field = key.split(".")
            if not getattr(getattr(cfg, sec), field):
                raise SystemExit(f"group {g} needs its own simulated world: add {how}")
    det_path = Path(cfg.output_dir) / "models" / "detector.pkl"
    if not det_path.exists():
        train_detector(cfg, cfg.seed).save(det_path)
    t0 = time.time()
    run = partial(run_seed, cfg=cfg, det_path=str(det_path), abl=abl, groups=groups)
    per_seed = map_seeds(run, range(n_seeds), a.workers, "ablations (" + ", ".join(groups) + ")")
    for group in groups:
        out = ensure_dir(Path(cfg.output_dir) / "ablation" / group)
        rows = attach_net_asr([r for res in per_seed for r in res[group]])
        agg = write_tables(rows, out, f"ablation_{group}")
        plot_bars(agg, "ASR", out / "fig_asr.png")
        print(f"\n=== Ablation group: {group} (all groups: {time.time() - t0:.1f}s) ===")
        print(to_markdown(agg))


if __name__ == "__main__":
    main()
