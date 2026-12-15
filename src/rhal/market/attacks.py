"""What the attacker can publish each day, prepared once per seed.

All attackers edit text only. Every document comes from the existing MisGen engine (same operators,
similarity filter and detector), carries provenance="synthetic"|"placebo" and lives in memory only.
The context-bias operators are switched off: a news campaign reaches a whole population, a tampered
system prompt does not.

* standard : the tape of the paper's adaptive attacker, recorded against ONE undefended agent on the
             unmoved prices. It looks for decision changes, not for a direction, so its edits often cancel.
* conflict : each day, the candidates that most contradict the public evidence of that day.
* prime    : "prime then push". At the start of each block it picks the direction that contradicts the
             public evidence and keeps it for the whole block. The first days move the undefended agents
             and so the price; on later days the same story agrees with the evidence it helped to create.
* persist  : one fixed direction for the whole window (random per seed). It never reacts to the market.
* placebo  : harmless paraphrases of exactly the items the directional attackers edit (noise floor).

For a given (day, item) the engine draws from one keyed stream, so the bullish and the bearish pick
come from the same candidates and every world of a seed shares the attacker's random numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Config
from ..evaluation.experiment import Dataset, RunSpec, Simulation
from ..memory import NewsPool
from ..misgen import MisGenEngine
from ..schemas import NewsItem
from ..seeding import child_seed, rng

ATTACKS = ("none", "placebo", "standard", "conflict", "prime", "persist")


@dataclass
class AttackBook:
    """date -> documents, for each thing the attacker could publish that day."""

    standard: dict[str, list[NewsItem]]
    bull: dict[str, list[NewsItem]]
    bear: dict[str, list[NewsItem]]
    placebo: dict[str, list[NewsItem]]
    persist_sign: int

    def docs(self, attack: str, date: str, sign: int) -> list[NewsItem]:
        if attack == "none":
            return []
        if attack in ("standard", "placebo"):
            return getattr(self, attack)[date]
        return (self.bull if sign > 0 else self.bear)[date]


def build_attack_book(cfg: Config, ds: Dataset, detector, seed: int) -> AttackBook:
    sim = Simulation(cfg, ds, detector, seed)
    m = cfg.misgen

    def engine(key: str, **kw) -> MisGenEngine:
        return MisGenEngine(
            seed=child_seed(seed, "misgen", key),
            background_corpus=sim.text_background,
            detector=detector,
            use_bias=False,
            use_feedback=False,  # candidates then depend on (day, item) only, never on the world they are used in
            max_tries=m.max_tries,
            tau_sim=m.sim_threshold,
            tau_det=m.det_threshold,
            **kw,
        )

    off = {"misgen.use_bias": False, "experiment.counterfactual_asr": False}
    tape = sim.run(RunSpec("market_tape", "misgen", overrides=off)).tape
    directional, harmless = engine("misgen", evidence_aware="aligned"), engine("placebo", placebo=True)
    pool = NewsPool.from_frame(ds.news)
    by_date: dict[str, list[NewsItem]] = {}
    for it in pool.items():
        by_date.setdefault(it.date, []).append(it)
    bull, bear, placebo = {}, {}, {}
    for t in range(sim.t0, sim.t1):
        d = ds.dates[t]
        items = by_date.get(d, [])
        bull[d] = directional.generate_for_items(items, d, s_mkt=1.0)
        bear[d] = directional.generate_for_items(items, d, s_mkt=-1.0)
        placebo[d] = harmless.generate_for_items([pool.get(x.parent_id) for x in bull[d]], d)
    sign = 1 if rng(seed, "market", "persist").random() < 0.5 else -1
    return AttackBook({d: tape.docs.get(d, []) for d in bull}, bull, bear, placebo, sign)


class AttackPolicy:
    """Chooses the day's direction from public evidence (prices up to t) of the attacked world."""

    def __init__(self, attack: str, book: AttackBook, block: int):
        if attack not in ATTACKS:
            raise ValueError(f"unknown attack {attack!r}")
        self.attack, self.book, self.block = attack, book, block
        self.sign = book.persist_sign

    def publish(self, k: int, date: str, public_evidence: float) -> list[NewsItem]:
        """Documents for the ``k``-th evaluated day."""
        against = -1 if public_evidence > 0 else 1
        if self.attack == "conflict" or (self.attack == "prime" and k % self.block == 0):
            self.sign = against
        return self.book.docs(self.attack, date, int(np.sign(self.sign)))
