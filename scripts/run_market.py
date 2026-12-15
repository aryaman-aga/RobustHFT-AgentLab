"""Endogenous-market grid: defended share x price impact x attack, paired by seed.

    PYTHONPATH=src python scripts/run_market.py --seeds 30 --shares 0 0.5 1 --impacts 0 0.02 0.05 --out outputs/market_kill

Each seed is saved as soon as it finishes (``seeds/<seed>.csv``), so an interrupted run resumes where it
stopped. ``config.json`` records the settings; a folder with other settings is refused, never mixed.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pandas as pd
from _common import base_parser, parse_overrides
from _parallel import map_seeds

from rhal.config import load_config
from rhal.evaluation.experiment import Simulation, prepare_dataset, train_detector
from rhal.market import ATTACKS, build_attack_book, run_market


def one_seed(seed: int, config: str, overrides: dict, shares, impacts, attacks, gain: bool, out: str) -> str:
    path = Path(out) / "seeds" / f"{seed}.csv"
    if path.exists():
        return str(path)
    cfg = load_config(config, overrides)
    ds, det = prepare_dataset(cfg, seed), train_detector(cfg, cfg.seed)
    sim = Simulation(cfg, ds, det, seed)
    scorer = sim.reader() if cfg.agent.text_scorer == "llm" else None
    book = build_attack_book(cfg, ds, det, seed)
    rows = []
    for s in shares:
        for e in impacts:
            rows += run_market(cfg, ds, book, sim.text_background, seed, s, e, attacks, gain=gain, scorer=scorer)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.rename(path)
    return str(path)


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--shares", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--impacts", type=float, nargs="+", default=[0.0, 0.02, 0.05])
    p.add_argument("--attacks", nargs="+", default=list(ATTACKS[1:]), choices=ATTACKS[1:])
    p.add_argument("--no-gain", action="store_true", help="skip the feedback-gain probe")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    over = parse_overrides(a.set)
    cfg = load_config(a.config, over)
    out = Path(a.out or "outputs/market")
    (out / "seeds").mkdir(parents=True, exist_ok=True)
    meta = {"config": cfg.model_dump(mode="json", exclude={"llm"}), "shares": a.shares, "impacts": a.impacts}
    meta |= {"attacks": a.attacks, "gain": not a.no_gain, "llm": [cfg.llm.provider, cfg.llm.model]}
    f = out / "config.json"
    if f.exists() and json.loads(f.read_text()) != meta:
        raise SystemExit(f"{out} holds a run with other settings; choose another --out")
    f.write_text(json.dumps(meta, indent=1))
    seeds = [cfg.seed + i for i in range(a.seeds or cfg.experiment.n_seeds)]
    fn = partial(
        one_seed,
        config=a.config,
        overrides=over,
        shares=a.shares,
        impacts=a.impacts,
        attacks=a.attacks,
        gain=not a.no_gain,
        out=str(out),
    )
    files = map_seeds(fn, seeds, a.workers, desc="market")
    pd.concat([pd.read_csv(x) for x in files]).to_csv(out / "runs.csv", index=False)
    print(f"saved {out / 'runs.csv'} ({len(files)} seeds)")


if __name__ == "__main__":
    main()
