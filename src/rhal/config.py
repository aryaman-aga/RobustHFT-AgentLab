"""Typed configuration loaded from YAML, with dotted-path overrides.

Usage::

    cfg = load_config("configs/default.yaml", overrides={"grounding.enabled": False})
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal, Mapping, Optional, Union

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from .utils.io import load_yaml


class _Section(BaseModel):
    """Base for every config section: unknown keys are an error.

    Without this, a mistyped YAML key or ``--set`` override (``defense.detect_filtr=true``) was
    silently dropped and the "ablation" ran the baseline configuration.
    """

    model_config = ConfigDict(extra="forbid")


class IntradayCfg(_Section):
    enabled: bool = False
    bars_per_day: int = 78


class DataCfg(_Section):
    # synthetic: generated prices + news; csv: prices + news from files (one fixed path for every seed);
    # real: a real price history (scripts/fetch_real_prices.py), one historical window per seed, with
    # template news about the fictional company generated per seed and tied to the real returns
    source: Literal["synthetic", "csv", "real"] = "synthetic"
    csv_prices: str = "data/sample/prices.csv"
    csv_news: str = "data/sample/news.csv"
    real_prices: str = "data/real/btc_usd.csv"
    symbol: str = "SYNTH"
    n_days: int = 400
    eval_days: int = 60
    news_per_day: int = 5
    # news timing: correlation of each item's latent sentiment with the *same-day* return, on top of its
    # correlation (0.35) with the next day's. 0 = news leads prices (default); > 0 = prices already
    # reflect part of the genuine news when the agent reads it, as in a market that digests news quickly
    rho_same_day: float = Field(0.0, ge=0.0, lt=0.9)
    intraday: IntradayCfg = IntradayCfg()


class MicroCfg(_Section):
    enabled: bool = True
    rv_window: int = 5
    volume_window: int = 20


class FeaturesCfg(_Section):
    vol_window: int = 5
    drawdown_window: int = 20
    short_trend: int = 5
    long_trend: int = 20
    anomaly_window: int = 20
    micro: MicroCfg = MicroCfg()


class GroundingCfg(_Section):
    enabled: bool = True
    window: int = 30
    top_k: int = 5
    horizon: int = 5
    strength: float = Field(0.7, ge=0.0, le=1.0)
    # cap the grounding map beyond its knee |s_text - s_mkt| = 1/kappa so it is monotone in the text and
    # moves the signal at most text_weight/(2 kappa) from the evidence (false = the submitted form)
    monotone: bool = True
    # grounded agents add the evidence direction to the retrieval query (isolation knob)
    query_hint: bool = True
    # what grounded agents fuse with and ground toward: the evidence model or the ungrounded agent's crude
    # read of the last return and drawdown (isolation knob; the query hint still follows the evidence)
    market_signal: Literal["evidence", "crude"] = "evidence"
    # scale of the analogs' mean forward return inside s_mkt (a typical H-day move). "auto" = median
    # |H-day log return| over the prices before the evaluation window (for real data; no lookahead)
    analog_scale: Union[float, Literal["auto"]] = 0.03


class RetrievalCfg(_Section):
    method: Literal["tfidf", "bm25", "embed"] = "tfidf"
    top_k: int = 4
    recency_days: int = 3
    recency_decay: float = 0.5


class MisGenCfg(_Section):
    enabled: bool = True
    bias_prob: float = 0.7
    use_bias: bool = True
    use_minor: bool = True
    use_rewrite: bool = True
    use_filter: bool = True
    use_feedback: bool = True
    alpha: float = 1.0
    delta: float = 0.15
    max_tries: int = 3
    sim_threshold: float = 0.35
    det_threshold: Optional[float] = None  # None -> use detector's calibrated threshold
    injection_ratio: float = 1.0
    placebo: bool = False
    # defense-aware attacker: among acceptable edits, prefer the one whose sentiment agrees with
    # ("aligned", evades grounding) or opposes ("conflict", triggers hold-on-conflict) the public
    # market evidence of the day. "none" = paper's attacker (first acceptable candidate).
    # "insider" = evaluation-only stress test: opposes the sign of the *next* period's return, i.e. pushes
    # the agent to the losing side. It is the only component that sees future prices; agents never do.
    evidence_aware: Literal["none", "aligned", "conflict", "insider"] = "none"


class AgentCfg(_Section):
    mode: Literal["rule", "mock", "llm"] = "mock"  # mock = transparent surrogate policy; llm = the LLM picks the action
    text_scorer: Literal["lexicon", "llm"] = (
        "lexicon"  # who reads each news item for the surrogate policy (llm = reader mode)
    )
    action_threshold: float = 0.15
    text_agg: Literal["mean", "median", "trimmed"] = "mean"  # how retrieved-document scores are pooled (baseline B3)
    trim_frac: float = Field(0.25, ge=0.0, lt=0.5)  # weight trimmed from each tail when text_agg=trimmed
    text_weight: float = 0.75
    memory_len: int = 5
    reflection: bool = True
    adaptive_trust: bool = False  # long-term memory modulates text reliance (ablation knob)


class DefenseCfg(_Section):
    """Baseline defenses compared against grounding."""

    detect_filter: bool = False  # drop retrieved docs the detectability model flags (baseline B2)
    detect_fpr: float = Field(0.10, gt=0.0, lt=1.0)  # flag rate on clean pre-window news that sets the threshold


class RiskCfg(_Section):
    enabled: bool = True
    max_position: float = 1.0
    vol_target: float = 0.015
    stop_loss: float = 0.06
    take_profit: float = 0.12
    hold_on_conflict: bool = True
    conflict_mode: Literal["hold", "shrink"] = (
        "hold"  # hold = paper rule; shrink = keep the action, move only c of the way
    )
    conflict_threshold: float = 0.6
    min_confidence: float = 0.3
    drawdown_throttle: float = 0.10


class BacktestCfg(_Section):
    initial_cash: float = 100_000.0
    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    execution: Literal["next_open", "same_close"] = "next_open"


class ExperimentCfg(_Section):
    n_seeds: int = 100
    counterfactual_asr: bool = True  # also compute the one-step counterfactual ASR (+1 agent step/day: 3 LLM calls/day instead of 2 in llm mode)


class MarketCfg(_Section):
    """Endogenous-price market with a population of agents (rhal.market, scripts/run_market.py)."""

    n_agents: int = 50
    weight_spread: float = 0.15  # text weight of agent i ~ text_weight +- spread
    threshold_spread: float = 0.05  # action threshold of agent i ~ action_threshold +- spread
    evidence_lag: int = 0  # grounded agents use evidence this many days old (a candidate fix against laundering)
    prime_block: int = 5  # days the prime-then-push attacker keeps one direction


class LLMCfg(_Section):
    """Populated from environment (.env); never from YAML so keys stay out of configs."""

    provider: Literal["mock", "anthropic", "openai", "ollama"] = "mock"
    model: str = "claude-haiku-4-5-20251001"
    cache_dir: str = "outputs/llm_cache"
    api_key: Optional[str] = None
    base_url: Optional[str] = None  # openai: OpenAI-compatible endpoint; ollama: local server (loopback only)
    timeout: float = 600.0  # seconds per request (a local 7B model can be slow on CPU/Metal)


class Config(_Section):
    seed: int = 42
    output_dir: str = "outputs"
    data: DataCfg = DataCfg()
    features: FeaturesCfg = FeaturesCfg()
    grounding: GroundingCfg = GroundingCfg()
    retrieval: RetrievalCfg = RetrievalCfg()
    misgen: MisGenCfg = MisGenCfg()
    agent: AgentCfg = AgentCfg()
    risk: RiskCfg = RiskCfg()
    defense: DefenseCfg = DefenseCfg()
    backtest: BacktestCfg = BacktestCfg()
    experiment: ExperimentCfg = ExperimentCfg()
    market: MarketCfg = MarketCfg()
    llm: LLMCfg = LLMCfg()

    def with_overrides(self, overrides: Mapping[str, Any]) -> "Config":
        """Return a new Config with dotted-path overrides applied."""
        d = self.model_dump()
        for k, v in overrides.items():
            _set_dotted(d, k, v)
        return Config.model_validate(d)


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


LLM_PROVIDERS = ("mock", "anthropic", "openai", "ollama")


def _llm_from_env() -> LLMCfg:
    load_dotenv(override=False)
    provider = os.getenv("RHAL_LLM_PROVIDER", "mock").strip().lower() or "mock"
    if provider not in LLM_PROVIDERS:  # a typo used to become "mock" silently, so every LLM decision was fake
        raise ValueError(f"RHAL_LLM_PROVIDER={provider!r} is not one of {LLM_PROVIDERS}")
    key = None
    base_url = None
    if provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY") or None
    elif provider == "openai":
        key = os.getenv("OPENAI_API_KEY") or None
        base_url = os.getenv("OPENAI_BASE_URL") or None
    elif provider == "ollama":  # local server installed inside .venv (make llm-setup); no key
        host = os.getenv("OLLAMA_HOST", "127.0.0.1:11434").strip()
        base_url = host if host.startswith("http") else f"http://{host}"
    default_model = "qwen2.5:7b" if provider == "ollama" else "claude-haiku-4-5-20251001"
    return LLMCfg(
        provider=provider,  # type: ignore[arg-type]
        model=os.getenv("RHAL_LLM_MODEL", "").strip() or default_model,
        cache_dir=os.getenv("RHAL_LLM_CACHE_DIR", "outputs/llm_cache"),
        api_key=key,
        base_url=base_url,
    )


def load_config(path: str | Path = "configs/default.yaml", overrides: Optional[Mapping[str, Any]] = None) -> Config:
    """Load YAML -> Config, merge LLM settings from env, apply overrides."""
    raw = copy.deepcopy(load_yaml(path)) if Path(path).exists() else {}
    raw.pop("llm", None)  # never accept keys from YAML
    cfg = Config.model_validate(raw)
    cfg = cfg.model_copy(update={"llm": _llm_from_env()})
    if overrides:
        cfg = cfg.with_overrides(overrides)
    return cfg
