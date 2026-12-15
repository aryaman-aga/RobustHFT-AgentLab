"""Twin endogenous markets: the same shocks and genuine news, with and without the attack.

Price formation
---------------
The synthetic price path F is the *fundamental*: what the price would be if the agents did not trade.
Let X_t in [0, 1] be the population's mean position after the orders decided at close t-1. Then

    log P_t = log F_t + eta * X_t        (open, high, low and close of day t alike)

i.e. permanent linear impact of net order flow (the increments of X). ``eta`` (market.impact) is the log
price move if the whole population goes from flat to fully invested. Orders decided at close t execute at
the already moved open of t+1. eta = 0 is the exogenous-price setting of the paper, reproduced exactly
(tests/test_market.py). ASSUMPTIONS: one asset, no decay of impact, fundamentals do not react to price.

Channels
--------
In the attacked world A a fooled agent differs from its clean twin (world C) because it read other text,
because other fooled agents moved the price it trusts, or because its own state drifted. To separate these,
each day every agent also decides from its CLEAN twin's memory and position with
    (attacked text, clean prices)  -> text channel
    (clean text, attacked prices)  -> price channel: misinformation "laundered" through the market
    (attacked text, attacked prices) -> both
These probes never write back to either world.

No lookahead: features at day t are rebuilt from prices[: t + 1] only.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from ..agent.agent import TradingAgent
from ..agent.perception import Perceiver
from ..agent.policy import SurrogatePolicy
from ..agent.profile import Profile
from ..agent.risk import PortfolioState, RiskLayer
from ..agent.sentiment import score_sentiment
from ..backtest.engine import Backtester
from ..config import Config
from ..evaluation.experiment import Dataset, feature_columns
from ..features import build_feature_frame
from ..grounding import EvidenceBuilder
from ..memory import NewsPool, Retriever
from ..seeding import rng
from .attacks import AttackBook, AttackPolicy

OHLC = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class MarketSpec:
    attack: str = "none"
    defended: float = 0.0  # share of agents that use grounding
    impact: float = 0.0  # eta


class _DayCache:
    """Retriever proxy: agents with the same query on the same day and pool read the same documents."""

    def __init__(self, base: Retriever):
        self.base, self.doc_filter, self.key, self.hits = base, None, None, {}

    def retrieve(self, pool, query, date, all_dates, top_k=None):
        if self.key != (id(pool), date):
            self.key, self.hits = (id(pool), date), {}
        if query not in self.hits:
            self.hits[query] = self.base.retrieve(pool, query, date, all_dates, top_k)
        return self.hits[query]


class _Evidence:
    """Evidence proxy shared by all grounded agents of a world; optionally uses data ``lag`` days old."""

    def __init__(self, lag: int):
        self.lag, self.builder, self.memo = lag, None, {}

    def set(self, builder: EvidenceBuilder) -> None:
        self.builder, self.memo = builder, {}

    def at(self, t: int):
        if t not in self.memo:
            self.memo[t] = self.builder.build(t)
        return self.memo[t]

    def build(self, t: int):
        return self.at(t - self.lag)


class World:
    """One market: its price path, news pool, agents and portfolios."""

    def __init__(self, cfg: Config, ds: Dataset, retriever: Retriever, spec: MarketSpec, seed: int, scorer=None):
        self.cfg, self.ds, self.spec = cfg, ds, spec
        self.prices = ds.prices.copy()
        self.prices[OHLC] = self.prices[OHLC].astype(float)
        self.fund = ds.prices[OHLC].to_numpy(dtype=float)
        self.pool = NewsPool.from_frame(ds.news)
        self.evidence = _Evidence(cfg.market.evidence_lag)
        self.perceiver = Perceiver(ds.feats, _DayCache(retriever), ds.dates)
        n = cfg.market.n_agents
        g = rng(seed, "market", "population")  # same people in every world and for every defended share
        self.lam = np.clip(cfg.agent.text_weight + cfg.market.weight_spread * g.uniform(-1, 1, n), 0, 1)
        self.thr = cfg.agent.action_threshold + cfg.market.threshold_spread * g.uniform(-1, 1, n)
        # nested adoption: raising the defended share only adds defenders, never swaps them
        self.grounded = g.permutation(n) < int(round(spec.defended * n))
        self.agents = [self._agent(i, scorer or score_sentiment) for i in range(n)]
        self.state = [PortfolioState(cash=cfg.backtest.initial_cash) for _ in range(n)]
        self.bt = Backtester(fee_bps=cfg.backtest.fee_bps, slippage_bps=cfg.backtest.slippage_bps)
        self.x = 0.0

    def _agent(self, i: int, scorer) -> TradingAgent:
        r, gr = self.cfg.risk, bool(self.grounded[i])
        off = RiskLayer(
            enabled=False,
            max_position=r.max_position,
            vol_target=r.vol_target,
            stop_loss=r.stop_loss,
            take_profit=r.take_profit,
            hold_on_conflict=False,
            conflict_threshold=r.conflict_threshold,
            min_confidence=r.min_confidence,
            drawdown_throttle=r.drawdown_throttle,
        )
        return TradingAgent(
            perceiver=self.perceiver,
            evidence=self.evidence if gr else None,
            policy=SurrogatePolicy(float(self.thr[i]), scorer=scorer, monotone=self.cfg.grounding.monotone),
            risk=off,
            profile=Profile(symbol=self.cfg.data.symbol),
            memory_len=self.cfg.agent.memory_len,
            grounded=gr,
            kappa=self.cfg.grounding.strength,
            text_weight=float(self.lam[i]),
            query_hint=self.cfg.grounding.query_hint,
        )

    def features(self, t: int, shock: float = 0.0) -> pd.DataFrame:
        """Features from prices up to t. ``shock`` moves day t's bar by that many log points (gain probe)."""
        f, p = self.cfg.features, self.prices.iloc[: t + 1]
        if shock:
            p = p.copy()
            p.iloc[t, [p.columns.get_loc(c) for c in OHLC]] *= np.exp(shock)
        out = build_feature_frame(
            p,
            None,
            vol_window=f.vol_window,
            drawdown_window=f.drawdown_window,
            short_trend=f.short_trend,
            long_trend=f.long_trend,
            anomaly_window=f.anomaly_window,
            micro=True,
            rv_window=f.micro.rv_window,
            volume_window=f.micro.volume_window,
        )
        out["close"] = p["close"].to_numpy()
        return out

    def see(self, t: int, shock: float = 0.0) -> None:
        """Show the market of day t to every agent."""
        g, feats = self.cfg.grounding, self.features(t, shock)
        self.perceiver.feats = feats
        self.evidence.set(
            EvidenceBuilder(
                feats,
                ["z_" + c for c in feature_columns(True)],
                micro=True,
                window=g.window,
                horizon=g.horizon,
                top_k=g.top_k,
                analog_scale=float(g.analog_scale),
            )
        )

    def mark(self, t: int) -> None:
        for s in self.state:
            self.bt.mark(s, float(self.prices["close"].iat[t]))

    def decide(self, t: int) -> list:
        return [a.step(t, self.pool, s) for a, s in zip(self.agents, self.state)]

    def probe(self, t: int, pool: NewsPool, memories: list, states: list) -> list:
        """Decisions in THIS world's market with another text pool, memory and position; nothing is kept."""
        out = []
        for a, m, s in zip(self.agents, memories, states):
            own = a.memory
            a.memory = snapshot(m)
            out.append(a.step(t, pool, s))
            a.memory = own
        return out

    def clear(self, t: int, decisions: list) -> None:
        """Net order flow of day t's decisions moves every price of day t+1; orders fill at that open."""
        self.x = float(np.mean([d.target_position for d in decisions]))
        row = self.fund[t + 1] * np.exp(self.spec.impact * self.x) if self.spec.impact else self.fund[t + 1]
        self.prices.iloc[t + 1, [self.prices.columns.get_loc(c) for c in OHLC]] = row
        for d, s in zip(decisions, self.state):
            self.bt.execute(s, d.target_position, float(row[0]))
        self.mark(t + 1)
        r = float(np.log(self.prices["close"].iat[t + 1] / self.prices["close"].iat[t]))
        for a in self.agents:
            a.observe_return(r)


def snapshot(m):
    """Copy of an agent memory that a probe may append to (a step never edits older records)."""
    c = copy.copy(m)
    c.working = deque(m.working, maxlen=m.working.maxlen)
    return c


def signs(decisions: list) -> np.ndarray:
    return np.array([d.action.sign for d in decisions])


def targets(decisions: list) -> np.ndarray:
    return np.array([d.target_position for d in decisions])


def run_market(
    cfg: Config,
    ds: Dataset,
    book: AttackBook,
    background: list[str],
    seed: int,
    defended: float,
    impact: float,
    attacks: list[str],
    *,
    gain: bool = True,
    scorer=None,
    log: list | None = None,
) -> list[dict]:
    """One clean world and one attacked world per attack, in lockstep. Returns one row per attack."""
    r = cfg.retrieval
    retr = Retriever(r.method, r.top_k, r.recency_days, r.recency_decay, background=background)

    scorer = lru_cache(maxsize=None)(scorer or score_sentiment)  # pure function of the text, read by every agent

    def world(attack: str) -> World:
        return World(cfg, ds, retr, MarketSpec(attack, defended, impact), seed, scorer)

    clean, hit = world("none"), {a: world(a) for a in attacks}
    policy = {a: AttackPolicy(a, book, cfg.market.prime_block) for a in attacks}
    n = len(ds.dates)
    t0, t1 = n - cfg.data.eval_days - 1, n - 1
    rec: dict[str, list[dict]] = {a: [] for a in attacks}
    gains = []
    for k, t in enumerate(range(t0, t1)):
        date = ds.dates[t]
        sigma = float(np.diff(np.log(clean.prices["close"].to_numpy()[t - 20 : t + 1])).std())
        clean.see(t)
        clean.mark(t)
        mem, st = [snapshot(a.memory) for a in clean.agents], copy.deepcopy(clean.state)
        if gain:  # how strongly today's price pulls tomorrow's orders: dX/dlogP, by a one-sigma central difference
            xs = []
            for e in (sigma, -sigma):
                clean.see(t, e)
                xs.append(targets(clean.probe(t, clean.pool, mem, st)))
            gains.append((xs[0] - xs[1]) / (2 * sigma))  # one number per agent
            clean.see(t)
        d_c = clean.decide(t)
        a_c, cert = signs(d_c), np.array([d.certified for d in d_c])
        for name, w in hit.items():
            w.see(t)
            w.mark(t)
            s_pub = w.evidence.at(t).market_signal  # public: prices of the attacked market up to t
            w.pool.extend(policy[name].publish(k, date, s_pub))
            d_text, d_price = clean.probe(t, w.pool, mem, st), w.probe(t, clean.pool, mem, st)
            a_text, a_price = signs(d_text), signs(d_price)
            a_both = signs(w.probe(t, w.pool, mem, st))
            d_w = w.decide(t)
            rec[name].append(
                {
                    "flip": signs(d_w) != a_c,
                    "text": a_text != a_c,
                    "price": a_price != a_c,
                    "both": a_both != a_c,
                    "cert": cert,
                    "cert_broken": cert & (a_price != a_c),
                    "x_text": targets(d_text) - targets(d_c),
                    "x_price": targets(d_price) - targets(d_c),
                    "disp": float(np.log(w.prices["close"].iat[t] / clean.prices["close"].iat[t])),
                    "dev": s_pub - clean.evidence.at(t).market_signal,
                }
            )
            if log is not None:
                log.append({"attack": name, "t": t, "clean": a_c.tolist(), "hit": signs(d_w).tolist()})
            w.clear(t, d_w)
        clean.clear(t, d_c)
    rho = impact * np.mean(gains, axis=0) if gain else np.full(cfg.market.n_agents, np.nan)  # feedback gain per agent
    rows = []
    for name, w in hit.items():
        base = {
            "seed": seed,
            "defended": defended,
            "impact": impact,
            "attack": name,
            "gain": float(np.mean(rho)),
            "disp_mean": float(np.mean([abs(x["disp"]) for x in rec[name]])),
            "disp_max": float(np.max([abs(x["disp"]) for x in rec[name]])),
            "evidence_dev": float(np.mean([abs(x["dev"]) for x in rec[name]])),
        }
        for who, mask in (("all", slice(None)), ("grounded", w.grounded), ("naive", ~w.grounded)):
            idx = np.arange(len(w.agents))[mask]
            for key in ("flip", "text", "price", "both", "cert"):
                v = np.array([x[key][idx] for x in rec[name]])
                base[f"{key}_{who}"] = float(v.mean()) if v.size else float("nan")
            # daily net order of the group caused by each channel alone (the linear model's T and its response)
            for key in ("x_text", "x_price"):
                v = np.array([x[key][idx] for x in rec[name]])
                base[f"{key}_{who}"] = float(np.abs(v.mean(axis=1)).mean()) if v.size else float("nan")
            base[f"gain_{who}"] = float(np.mean(rho[idx])) if len(idx) else float("nan")
            c, b = (np.array([x[q][idx] for x in rec[name]]) for q in ("cert", "cert_broken"))
            base[f"cert_broken_{who}"] = float(b.sum() / c.sum()) if c.size and c.sum() else float("nan")
            eq = np.array([[w.state[i].equity, clean.state[i].equity] for i in idx])
            base[f"loss_{who}"] = (
                float(np.mean((eq[:, 1] - eq[:, 0]) / cfg.backtest.initial_cash)) if len(eq) else float("nan")
            )
        rows.append(base)
    return rows
