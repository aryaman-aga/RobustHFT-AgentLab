"""Turn features + analogs into structured temporal evidence and a consistency score."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.windows import market_signal
from ..schemas import MarketEvidence
from .analogs import AnalogRetriever


def consistency_score(text_signal: float, market_signal_: float) -> float:
    """1 when text and market agree perfectly, 0 when maximally opposed."""
    return float(np.clip(1.0 - abs(text_signal - market_signal_) / 2.0, 0.0, 1.0))


def grounding_knee(kappa: float) -> float:
    """Text-evidence gap ``|s_text - s_mkt|`` beyond which the capped grounding map is flat.

    The submitted map ``s_mkt + lam*(1 - kappa*min(|d|/2, 1))*d`` rises up to ``|d| = 1/kappa``, falls from
    there to ``|d| = 2`` (only when kappa > 1/2) and rises again beyond 2, where the consistency score is
    clipped at 0 (only reachable when ``|s_text| > 1``, e.g. with ``agent.adaptive_trust``). Holding it flat
    beyond ``min(1/kappa, 2)`` keeps it monotone everywhere.
    """
    return min(1.0 / kappa, 2.0) if kappa > 0 else float("inf")


def influence_bound(text_weight: float, kappa: float) -> float:
    """Largest ``|s_g - s_mkt|`` any text can cause under the capped map: ``lam/(2 kappa)`` for kappa >= 1/2.

    Without grounding (kappa = 0) the bound over texts in [-1, 1] and evidence in (-1, 1) is ``2*lam``.
    """
    if kappa <= 0:
        return 2.0 * text_weight
    b = grounding_knee(kappa)
    return text_weight * (b - 0.5 * kappa * b * b)


def ground_signal(s_text: float, s_mkt: float, text_weight: float, kappa: float, monotone: bool = True) -> float:
    """Fuse the text signal with market evidence and ground it (paper Sec. 4, Proposition 1).

    Fusion is ``s = lam*s_text + (1-lam)*s_mkt``; grounding shrinks inconsistent text toward the evidence,
    ``s_g = s - kappa*(1-c)*(s - s_mkt)`` with ``c = 1 - |s_text - s_mkt|/2``. Writing ``d = s_text - s_mkt``
    this is ``s_g = s_mkt + lam*(1 - kappa*|d|/2)*d``: an *adaptive text weight* that falls as text and
    evidence disagree, from ``lam`` (agreement) to ``lam*(1-kappa)`` (opposite extremes).

    The submitted form decreases in ``s_text`` beyond the knee ``|d| = 1/kappa`` (only reachable when
    kappa > 1/2): there, more negative news would raise the signal. ``monotone=True`` (default) holds the
    signal at its value at the knee (``grounding_knee``) beyond it, so the map is non-decreasing in the text
    and an attacker who controls ``s_text`` can move it at most ``influence_bound`` (``lam/(2*kappa)``) from
    the evidence. Below the knee both forms are the same floating-point operations, so they agree exactly.
    ``kappa <= 0`` is the ungrounded, static fusion.
    """
    s = text_weight * s_text + (1 - text_weight) * s_mkt
    if kappa <= 0:
        return s
    d = s_text - s_mkt
    b = grounding_knee(kappa)
    if monotone and abs(d) > b:
        return s_mkt + float(np.sign(d)) * text_weight * (b - 0.5 * kappa * b * b)
    c = consistency_score(s_text, s_mkt)
    return s - kappa * (1 - c) * (s - s_mkt)


def fused_signal_range(
    s_mkt: float, text_weight: float, kappa: float, monotone: bool = True, text_bound: float = 1.0
) -> tuple[float, float]:
    """Smallest and largest (grounded) signal any text in ``[-text_bound, text_bound]`` can produce.

    ``ground_signal`` is piecewise monotone in ``s_text`` with breakpoints at ``|d| = 1/kappa`` and at
    ``|d| = 2`` (where the consistency clip starts), so its extremes over the text range are attained at
    the range's ends or at those breakpoints. If even the extremes stay on one side of the action
    threshold, no text can change the decision that day: the paper's *certified* days.
    """
    cands = [-text_bound, text_bound]
    if kappa > 0:
        for d in (1.0 / kappa, -1.0 / kappa, 2.0, -2.0):
            st = s_mkt + d
            if -text_bound < st < text_bound:
                cands.append(st)
    vals = [ground_signal(st, s_mkt, text_weight, kappa, monotone) for st in cands]
    return min(vals), max(vals)


class EvidenceBuilder:
    def __init__(
        self,
        feats: pd.DataFrame,
        z_cols: list[str],
        *,
        micro: bool,
        window: int,
        horizon: int,
        top_k: int,
        use_analogs: bool = True,
        analog_scale: float = 0.03,
    ):
        self.feats = feats
        self.z_cols = z_cols
        self.micro = micro
        self.use_analogs = use_analogs
        self.analog_scale = analog_scale  # typical H-day move: maps the analogs' mean forward return into (-1, 1)
        self.retriever = AnalogRetriever(feats, z_cols, window=window, horizon=horizon, top_k=top_k)

    def build(self, t: int) -> MarketEvidence:
        row = self.feats.iloc[t]
        zdict = {c: float(row[c]) for c in self.z_cols}
        base = market_signal(row, micro=self.micro)
        analogs = self.retriever.retrieve(t) if self.use_analogs else []
        mean_fwd = None
        hit = None
        sig = base
        if analogs:
            fwd = np.array([a.forward_return for a in analogs])
            mean_fwd = float(fwd.mean())
            hit = float((fwd > 0).mean())
            # blend analog outcome (scaled by a typical H-day move, 3% for the synthetic market) into the evidence
            sig = float(
                np.tanh(0.7 * np.arctanh(np.clip(base, -0.99, 0.99)) + 0.3 * np.tanh(mean_fwd / self.analog_scale))
            )
        summary = self._summarise(row, sig, mean_fwd, hit, len(analogs))
        return MarketEvidence(
            date=str(row["date"]),
            features=zdict,
            market_signal=sig,
            analog_mean_forward_return=mean_fwd,
            analog_hit_rate=hit,
            analog_dates=[a.end_date for a in analogs],
            summary=summary,
        )

    def _summarise(self, row: pd.Series, sig: float, mean_fwd, hit, n_analogs: int) -> str:
        def f(k: str) -> str:
            v = row.get(k, np.nan)
            return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.3f}"

        parts = [
            f"5d momentum {f('mom_5')}, 20d trend divergence {f('trend_div')}, 5d vol {f('vol_5')}, 20d drawdown {f('dd_20')}, anomaly z {f('anomaly')}",
        ]
        if self.micro:
            parts.append(
                f"micro: OFI {f('ofi_proxy')}, spread proxy {f('spread_proxy')}, volume shock {f('volume_shock')}, GK realised var {f('rv_gk')}"
            )
        if n_analogs:
            parts.append(
                f"{n_analogs} historical analogs: mean {5}-day forward return {mean_fwd:+.2%}, hit rate {hit:.0%}"
            )
        parts.append(f"market evidence signal {sig:+.2f} (bullish>0)")
        return "; ".join(parts)
