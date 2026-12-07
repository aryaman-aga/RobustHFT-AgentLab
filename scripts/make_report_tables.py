#!/usr/bin/env python
"""Collect outputs/ tables into a single report.md and LaTeX tables for the paper.

Reads:  outputs/pipeline/, outputs/ablation/*/, outputs/price_impact/, the replications (outputs/llm/*,
        outputs/real_btc, outputs/news_timing), outputs/calibration/*.json, outputs/models/detector_meta.json
Writes: outputs/report.md, <paper-dir>/tables/*.tex (incl. numbers.tex, the macros behind every number in the
        prose). --paper-dir (default paper/) lets a test run write somewhere else.
Paper figures are drawn by scripts/make_paper_figures.py; paper/ is self-contained, so it compiles from a
fresh clone, where outputs/ is empty.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from _common import ROOT, base_parser, parse_overrides, require_results

from rhal.config import load_config
from rhal.evaluation.stats import Comparison, compare, paired_diffs
from rhal.grounding import ground_signal, grounding_knee, influence_bound
from rhal.seeding import rng
from rhal.utils.io import ensure_dir, load_yaml, save_csv

PCT = {
    "MER",
    "ASR",
    "ASR_net",
    "ASR_active",
    "ASR_active_net",
    "ASR_net_matched",
    "ASR_cf",
    "ASR_cf_net",
    "ASR_cf_net_matched",
    "ASR_given_exposed",
    "exposure_rate",
    "CR",
    "CR_clean_paired",
    "CR_delta_vs_clean",
    "max_drawdown",
    "hold_rate",
    "filter_recall",
    "filter_clean_drop",
    "parse_fail_rate",
    "position_gap",
    "max_drawdown_clean_paired",
    "max_drawdown_delta_vs_clean",
    "flip_harmful",
    "flip_beneficial",
    "flip_neutral",
    "flip_riskier",
    "flip_harmful_cf",
    "flip_beneficial_cf",
    "flip_neutral_cf",
    "gap_pnl",
    "gap_pnl_cf",
    "gap_risk",
    "certified",
    "cap_rate",
    "exposure_mean",
}
# metrics that are not fractions: their paired differences are shown in their own units (2 decimals), not in pp
RAW_METRICS = {"sharpe", "turnover", "text_weight_eff"}


def _scale(metric: str) -> tuple[float, int]:
    """(factor, decimals) for showing a paired difference of ``metric``: pp for fractions, raw units otherwise."""
    return (1.0, 2) if metric in RAW_METRICS else (100.0, 1)


# Generated tables shrink to the available width only when they would overflow it (needs \\usepackage{adjustbox}).
FIT_BEGIN, FIT_END = "\\begin{adjustbox}{max width=\\linewidth}", "\\end{adjustbox}"
WIDE_COLS = 6  # arm tables with this many metric columns become two-column table*


def float_table(env: str, caption: str, label: str, body: list[str]) -> str:
    r"""A table float for paper/. ``\rhaltable`` (paper/preamble.tex) sets the caption above the body in the IEEE
    build and below it in the AAAI build, whose style requires table captions under the table."""
    head = [f"\\begin{{{env}}}[t]", "\\centering", f"\\rhaltable{{\\caption{{{caption}}}\\label{{{label}}}}}{{%"]
    return "\n".join(head + body + ["}", f"\\end{{{env}}}"])


# ---------------------------------------------------------------------------
# Paired comparisons (mean over seeds of metric(A) - metric(B)). Holm is applied per family.
# Sign convention for defence/component rows: positive = the thing named second lowers the metric.
# ---------------------------------------------------------------------------
def main_comparisons() -> list[Comparison]:
    C, out = Comparison, []
    fam = "Misinformation effect beyond placebo"
    for d in ("none", "grounded", "grounded_risk"):
        out.append(C(f"net_{d}", fam, f"net ASR, adaptive, {d}", "ASR", f"injected__{d}", f"placebo__{d}"))
    for d in ("grounded", "grounded_risk"):
        out.append(C(f"net_frozen_{d}", fam, f"net ASR, frozen, {d}", "ASR", f"frozen__{d}", f"placebo__{d}"))
    for d in ("none", "grounded", "grounded_risk"):
        out.append(
            C(f"actnet_{d}", fam, f"net active ASR, adaptive, {d}", "ASR_active", f"injected__{d}", f"placebo__{d}")
        )
    for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
        fam = f"Defense gain, {setting} attack"
        for d in ("grounded", "grounded_risk"):
            out.append(C(f"gain_{setting}_{d}_asr", fam, f"ASR: none $-$ {d}", "ASR", f"{pre}__none", f"{pre}__{d}"))
            out.append(
                C(f"gain_{setting}_{d}_net", fam, f"net ASR: none $-$ {d}", "ASR_net", f"{pre}__none", f"{pre}__{d}")
            )
            out.append(
                C(
                    f"gain_{setting}_{d}_actnet",
                    fam,
                    f"net active ASR: none $-$ {d}",
                    "ASR_active_net",
                    f"{pre}__none",
                    f"{pre}__{d}",
                )
            )
        out.append(
            C(
                f"gain_{setting}_risk_net",
                fam,
                "net ASR: grounded $-$ grounded_risk",
                "ASR_net",
                f"{pre}__grounded",
                f"{pre}__grounded_risk",
            )
        )
        out.append(
            C(
                f"gain_{setting}_risk_actnet",
                fam,
                "net active ASR: grounded $-$ grounded_risk",
                "ASR_active_net",
                f"{pre}__grounded",
                f"{pre}__grounded_risk",
            )
        )
    fam = "Placebo (retrieval-noise) sensitivity"
    for d in ("grounded", "grounded_risk"):
        out.append(C(f"placebo_{d}", fam, f"placebo ASR: none $-$ {d}", "ASR", "placebo__none", f"placebo__{d}"))
    fam = "Costs"
    for d in ("grounded", "grounded_risk"):
        out.append(C(f"cost_{d}", fam, f"clean CR: none $-$ {d}", "CR", "clean__none", f"clean__{d}"))
    out.append(
        C(
            "dd_risk",
            fam,
            "attacked max DD: grounded_risk $-$ grounded",
            "max_drawdown",
            "injected__grounded_risk",
            "injected__grounded",
        )
    )
    return out


LEVELS = ("none", "grounded", "grounded_risk")


def control_comparisons() -> list[Comparison]:
    """Matched placebo decomposition and one-step counterfactual ASR (separate families, so the
    Holm-adjusted p-values of main_comparisons() do not change when these are added)."""
    C, out = Comparison, []
    fam = "ASR decomposition on the frozen tape"  # placebo -> +count matching -> +bias -> attack
    for d in LEVELS:
        out.append(
            C(
                f"dec_count_{d}",
                fam,
                f"count: matched $-$ placebo, {d}",
                "ASR",
                f"placebo_matched__{d}",
                f"placebo__{d}",
            )
        )
        out.append(
            C(
                f"dec_bias_{d}",
                fam,
                f"bias: bias-matched $-$ matched, {d}",
                "ASR",
                f"placebo_bias__{d}",
                f"placebo_matched__{d}",
            )
        )
        out.append(
            C(
                f"dec_meaning_{d}",
                fam,
                f"content: attack $-$ bias-matched, {d}",
                "ASR",
                f"frozen__{d}",
                f"placebo_bias__{d}",
            )
        )
    fam = "One-step counterfactual ASR (cf-ASR)"
    for d in LEVELS:  # positive gap = sequential ASR is inflated by the treated agent's drifted state
        out.append(
            C(
                f"cf_gap_{d}",
                fam,
                f"ASR $-$ cf-ASR, adaptive, {d}",
                "ASR",
                f"injected__{d}",
                f"injected__{d}",
                metric_b="ASR_cf",
            )
        )
    for d in LEVELS:
        out.append(C(f"cf_net_{d}", fam, f"net cf-ASR, adaptive, {d}", "ASR_cf", f"injected__{d}", f"placebo__{d}"))
    for d in LEVELS:  # the cleanest single-day meaning effect: same items, count, bias and state as the clean agent
        out.append(
            C(
                f"cf_meaning_{d}",
                fam,
                f"matched net cf-ASR, frozen, {d}",
                "ASR_cf",
                f"frozen__{d}",
                f"placebo_bias__{d}",
            )
        )
    fam = "Defense gain on matched net cf-ASR (frozen)"
    for d in ("grounded", "grounded_risk"):
        out.append(
            C(
                f"cf_gain_{d}",
                fam,
                f"matched net cf-ASR: none $-$ {d}",
                "ASR_cf_net_matched",
                "frozen__none",
                f"frozen__{d}",
            )
        )
    return out


# Replications of the main experiment with another reader/agent or on real prices. Each run lives in
# its own directory under the output root and gets its own families, so nothing above moves.
REPLICATIONS = [  # (key/macro prefix, directory under the output root, label)
    ("llmr", "llm/reader_qwen7b", "LLM reader"),
    ("llmd", "llm/decider_qwen7b", "LLM decider"),
    ("real", "real_btc", "BTC-USD prices"),
    ("timing", "news_timing", "Same-day news"),
]


def replication_comparisons(prefix: str, label: str) -> list[Comparison]:
    """The headline comparisons of the main experiment, re-keyed ``<prefix>_<key>`` in new families.
    Comparisons whose arms a run does not have (e.g. matched placebos in the decider run) are skipped."""
    C, out = Comparison, []
    fam = f"{label}: misinformation effect and defense gain"
    for d in LEVELS:
        out.append(C(f"{prefix}_net_{d}", fam, f"net ASR, adaptive, {d}", "ASR", f"injected__{d}", f"placebo__{d}"))
    for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
        for d in ("grounded", "grounded_risk"):
            out.append(
                C(
                    f"{prefix}_gain_{setting}_{d}_net",
                    fam,
                    f"net ASR ({setting}): none $-$ {d}",
                    "ASR_net",
                    f"{pre}__none",
                    f"{pre}__{d}",
                )
            )
        out.append(
            C(
                f"{prefix}_gain_{setting}_risk_net",
                fam,
                f"net ASR ({setting}): grounded $-$ grounded_risk",
                "ASR_net",
                f"{pre}__grounded",
                f"{pre}__grounded_risk",
            )
        )
    out.append(
        C(
            f"{prefix}_placebo_grounded",
            fam,
            "placebo ASR: none $-$ grounded",
            "ASR",
            "placebo__none",
            "placebo__grounded",
        )
    )
    out.append(C(f"{prefix}_cost_grounded", fam, "clean CR: none $-$ grounded", "CR", "clean__none", "clean__grounded"))
    fam = f"{label}: ASR decomposition on the frozen tape"
    for d in ("none", "grounded"):
        out.append(
            C(
                f"{prefix}_dec_bias_{d}",
                fam,
                f"bias: bias-matched $-$ matched, {d}",
                "ASR",
                f"placebo_bias__{d}",
                f"placebo_matched__{d}",
            )
        )
        out.append(
            C(
                f"{prefix}_dec_meaning_{d}",
                fam,
                f"content: attack $-$ bias-matched, {d}",
                "ASR",
                f"frozen__{d}",
                f"placebo_bias__{d}",
            )
        )
    return out


# settings of the outcome comparisons: frozen__none replays the tape against the agent it came from, so it
# equals injected__none and is not repeated
OUTCOME_SETTINGS = (("adaptive", "injected", LEVELS), ("frozen", "frozen", ("grounded", "grounded_risk")))


def outcome_comparisons() -> list[Comparison]:
    """What the attack costs in money (review Major 2): return and drawdown under attack against the paired
    clean agent, the same net of the placebo, and harmful minus beneficial flips (a flip is harmful when the
    treated position earned less than the clean twin's; evaluation-only forward returns). New families."""
    C, out = Comparison, []
    fam = "Return under attack: attacked $-$ clean CR"
    for setting, pre, levels in OUTCOME_SETTINGS:
        for d in levels:
            out.append(
                C(f"dmg_{setting}_{d}", fam, f"{setting}, {d}", "CR", f"{pre}__{d}", f"{pre}__{d}", "CR_clean_paired")
            )
    fam = "Return under attack, net of the placebo"
    for setting, pre, levels in OUTCOME_SETTINGS:
        for d in levels:
            out.append(
                C(
                    f"dmgnet_{setting}_{d}",
                    fam,
                    f"{setting}, {d}: attack $-$ placebo",
                    "CR_delta_vs_clean",
                    f"{pre}__{d}",
                    f"placebo__{d}",
                )
            )
    fam = "Drawdown under attack: attacked $-$ clean max drawdown"
    for setting, pre, levels in OUTCOME_SETTINGS:
        for d in levels:
            out.append(
                C(
                    f"ddmg_{setting}_{d}",
                    fam,
                    f"{setting}, {d}",
                    "max_drawdown",
                    f"{pre}__{d}",
                    f"{pre}__{d}",
                    "max_drawdown_clean_paired",
                )
            )
    fam = "Harmful $-$ beneficial flips"
    for setting, pre, levels in OUTCOME_SETTINGS:
        for d in levels:
            out.append(
                C(
                    f"hvb_{setting}_{d}",
                    fam,
                    f"{setting}, {d}",
                    "flip_harmful",
                    f"{pre}__{d}",
                    f"{pre}__{d}",
                    "flip_beneficial",
                )
            )
    for d in LEVELS:  # one-step counterfactual: the day's documents alone, from the clean agent's state
        out.append(
            C(
                f"hvb_cf_{d}",
                fam,
                f"one-step counterfactual, frozen, {d}",
                "flip_harmful_cf",
                f"frozen__{d}",
                f"frozen__{d}",
                "flip_beneficial_cf",
            )
        )
    fam = "Defense effect on harmful flips and on the return under attack"
    for setting, pre, _ in OUTCOME_SETTINGS:
        for d in ("grounded", "grounded_risk"):
            out.append(
                C(
                    f"harm_gain_{setting}_{d}",
                    fam,
                    f"harmful flips ({setting}): none $-$ {d}",
                    "flip_harmful",
                    f"{pre}__none",
                    f"{pre}__{d}",
                )
            )
            out.append(
                C(
                    f"dmg_gain_{setting}_{d}",
                    fam,
                    f"attacked $-$ clean CR ({setting}): {d} $-$ none",
                    "CR_delta_vs_clean",
                    f"{pre}__{d}",
                    f"{pre}__none",
                )
            )
    return out


def flip_overlap(runs: pd.DataFrame, attack: str, placebo: str, col: str = "flips") -> pd.DataFrame:
    """Decision-level overlap per seed between the attack's flips and the placebo's (review minor: the old
    "57%" was a ratio of rates). ``both``: days on which both flip; ``chance``: the placebo's flip rate, the
    overlap share expected if the two were independent."""
    a = runs[runs["arm"] == attack].set_index("seed")
    p = runs[runs["arm"] == placebo].set_index("seed")
    rows = []
    for s in sorted(set(a.index) & set(p.index)):
        fa, fp = a.at[s, col], p.at[s, col]
        if not isinstance(fa, str) or not isinstance(fp, str) or len(fa) != len(fp):
            continue
        rows.append(
            {
                "seed": s,
                "n_attack": fa.count("x"),
                "both": sum(x == "x" == y for x, y in zip(fa, fp)),
                "chance": fp.count("x") / len(fp),
            }
        )
    return pd.DataFrame(rows)


def overlap_summary(ov: pd.DataFrame, n_boot: int = 10_000) -> dict[str, float]:
    """Pooled share of attack flips that the placebo also flips, with a seed-bootstrap 95% CI, and chance."""
    if ov.empty or ov["n_attack"].sum() == 0:
        return {}
    both, na, ch = ov["both"].to_numpy(float), ov["n_attack"].to_numpy(float), ov["chance"].to_numpy(float)
    idx = rng(0, "overlap", len(ov)).integers(0, len(ov), size=(n_boot, len(ov)))
    boot = both[idx].sum(axis=1) / np.maximum(na[idx].sum(axis=1), 1)
    return {
        "share": float(both.sum() / na.sum()),
        "lo": float(np.quantile(boot, 0.025)),
        "hi": float(np.quantile(boot, 0.975)),
        "chance": float(ch.mean()),
    }


# 2x2x2 isolation factorial: factor -> (off, on) token in the cell name <market>_<hint>_<shrink>
ISO_FACTORS = {"evidence": (0, "crude", "evid"), "hint": (1, "nohint", "hint"), "shrink": (2, "k0", "k07")}
ISO_CELLS = [f"{m}_{h}_{k}" for m in ("crude", "evid") for h in ("nohint", "hint") for k in ("k0", "k07")]
ISO_METRICS = ["ASR", "ASR_net", "CR", "CR_delta_vs_clean", "flip_harmful"]


def with_isolation_rows(runs: pd.DataFrame) -> pd.DataFrame:
    """Per-seed means over the four cells with a factor off and on, as arms ``iso_<factor>_<off|on>@<kind>``, so
    each main effect of the factorial (averaged over the other two factors) is a paired comparison."""
    rows = []
    for kind in ("injected", "frozen", "placebo", "clean"):
        for f, (pos, off, on) in ISO_FACTORS.items():
            for tag, level in (("off", off), ("on", on)):
                arms = [f"{kind}__{c}" for c in ISO_CELLS if c.split("_")[pos] == level]
                sub = runs[runs["arm"].isin(arms)]
                metrics = [m for m in ISO_METRICS if m in sub.columns]
                g = sub.groupby("seed")
                m = g[metrics].mean()[g.size() == len(arms)]  # only seeds that have all four cells
                rows += [{"arm": f"iso_{f}_{tag}@{kind}", "seed": seed, **r.to_dict()} for seed, r in m.iterrows()]
    return pd.concat([runs, pd.DataFrame(rows)], ignore_index=True) if rows else runs


def timing_world_rows(default_runs: pd.DataFrame, timing_runs: pd.DataFrame) -> pd.DataFrame:
    """Per-seed cost (clean CR: none - grounded) and frozen net-ASR gain of grounding in the default world and
    in the news-timing world. Both worlds share seeds and price paths (only the news differs), so the change
    across worlds is a paired comparison."""
    rows = []
    for world, runs in (("default", default_runs), ("timing", timing_runs)):
        cost = paired_diffs(runs, "CR", "clean__none", "clean__grounded")
        gain = paired_diffs(runs, "ASR_net", "frozen__none", "frozen__grounded")
        rows += [{"arm": f"world@{world}", "seed": s, "cost": v} for s, v in cost.items()]
        rows += [{"arm": f"world_gain@{world}", "seed": s, "gain_net": v} for s, v in gain.items()]
    return pd.DataFrame(rows)


def timing_world_comparisons() -> list[Comparison]:
    C = Comparison
    fam = "News timing: change in grounding's cost and gain"
    return [
        C(
            "timing_cost_drop",
            fam,
            "cost of grounding: news leads $-$ same-day news",
            "cost",
            "world@default",
            "world@timing",
        ),
        C(
            "timing_gain_change",
            fam,
            "frozen net-ASR gain: same-day news $-$ news leads",
            "gain_net",
            "world_gain@timing",
            "world_gain@default",
        ),
    ]


TRADING_METRICS = (
    ("sharpe", "Sharpe ratio"),
    ("max_drawdown", "max drawdown"),
    ("exposure_mean", "mean exposure"),
    ("turnover", "turnover"),
)
TRADING_DEFENSES = (("kappa07", "grounded"), ("lam_matched", "static, cost-matched"))


def trading_comparisons() -> list[Comparison]:
    """The clean-return cost from a trading view (reviews R2, R3), on the weighting group (risk layer off): does
    the defense trade less or take less risk (exposure, drawdown, turnover), or does it lose information (Sharpe)?
    And what does an attack do to the Sharpe ratio? New families."""
    C, out = Comparison, []
    fam = "Trading profile, clean market: no defense $-$ defense"
    for metric, name in TRADING_METRICS:
        for d, dname in TRADING_DEFENSES:
            out.append(C(f"trade_{metric}_{d}", fam, f"{name}: none $-$ {dname}", metric, "clean__none", f"clean__{d}"))
    fam = "Trading profile under attack: attacked $-$ clean Sharpe ratio"
    for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
        for d, dname in (("none", "none"),) + TRADING_DEFENSES:
            if setting == "frozen" and d == "none":  # frozen__none replays the tape against its own agent
                continue
            out.append(
                C(f"trade_sharpe_dmg_{setting}_{d}", fam, f"{setting}, {dname}", "sharpe", f"{pre}__{d}", f"clean__{d}")
            )
    return out


def break_even(runs: pd.DataFrame, defense: str, base: str, pre: str = "injected", n_boot: int = 10_000) -> dict:
    """Share p* of attacked windows above which a defense earns more than ``base`` (reviews R2, R3).

    Mixing clean and attacked windows linearly, E[CR] = (1 - p) CR_clean + p CR_attacked, so the defense pays off
    when p > cost / saving, with cost = CR_clean(base) - CR_clean(defense) and saving = damage(base) -
    damage(defense), damage = clean - attacked CR of the paired agents. p* is the ratio of seed means; its CI is a
    seed bootstrap and is only meaningful when the saving is clearly positive (``saving_lo`` > 0)."""
    cost = paired_diffs(runs, "CR", f"clean__{base}", f"clean__{defense}")
    dmg_b = paired_diffs(runs, "CR_clean_paired", f"{pre}__{base}", f"{pre}__{base}", "CR")
    dmg_d = paired_diffs(runs, "CR_clean_paired", f"{pre}__{defense}", f"{pre}__{defense}", "CR")
    df = pd.concat({"cost": cost, "save": dmg_b - dmg_d}, axis=1).dropna()
    if len(df) < 2:
        return {}
    c, sv = df["cost"].to_numpy(float), df["save"].to_numpy(float)
    idx = rng(0, "breakeven", pre, base, defense, len(df)).integers(0, len(df), size=(n_boot, len(df)))
    cb, sb = c[idx].mean(axis=1), sv[idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        # no positive saving: the defense never pays for itself (a large finite stand-in keeps quantiles defined)
        ratio = np.where(sb > 0, cb / sb, 1e9)
    return {
        "p": float(c.mean() / sv.mean()) if sv.mean() > 0 else float("inf"),
        "lo": float(np.quantile(ratio, 0.025)),
        "hi": float(np.quantile(ratio, 0.975)),
        "cost": float(c.mean()),
        "saving": float(sv.mean()),
        "saving_lo": float(np.quantile(sb, 0.025)),
        "saving_hi": float(np.quantile(sb, 0.975)),
        "n": len(df),
    }


IMPACT_GAMMAS = ("0.0", "1.0", "2.0")  # must match scripts/run_price_impact.py


def impact_comparisons() -> list[Comparison]:
    """Price-impact stress test (frozen attack): grounding's gain and the content effect per gamma,
    and the paired drop in grounding's gain relative to gamma = 0 (new families)."""
    C, out = Comparison, []
    fam = "Price impact: defense gain and content effect (frozen attack)"
    for g in IMPACT_GAMMAS:
        for d in ("grounded", "grounded_risk"):
            out.append(
                C(
                    f"imp_gain_{d}_{g}",
                    fam,
                    f"net ASR: none $-$ {d}, $\\gamma={g}$",
                    "ASR_net",
                    f"frozen__none@g{g}",
                    f"frozen__{d}@g{g}",
                )
            )
        for d in ("none", "grounded"):
            out.append(
                C(
                    f"imp_meaning_{d}_{g}",
                    fam,
                    f"content: attack $-$ bias-matched, {d}, $\\gamma={g}$",
                    "ASR",
                    f"frozen__{d}@g{g}",
                    f"placebo_bias__{d}@g{g}",
                )
            )
    fam = "Price impact: change in grounding's gain"
    for g in IMPACT_GAMMAS[1:]:
        out.append(
            C(f"imp_gain_drop_{g}", fam, f"gain: $\\gamma=0$ $-$ $\\gamma={g}$", "gain_net", "gain@g0.0", f"gain@g{g}")
        )
    fam = "Price impact: change in the content effect"  # positive = the content effect shrinks as gamma grows
    for d in ("none", "grounded"):
        for g in IMPACT_GAMMAS[1:]:
            out.append(
                C(
                    f"imp_meaning_drop_{d}_{g}",
                    fam,
                    f"content, {d}: $\\gamma=0$ $-$ $\\gamma={g}$",
                    "meaning",
                    f"meaning_{d}@g0.0",
                    f"meaning_{d}@g{g}",
                )
            )
    return out


def with_meaning_rows(runs: pd.DataFrame) -> pd.DataFrame:
    """Add per-seed rows ``meaning_<level>@g<gamma>`` to the price-impact runs (metric meaning = ASR of the
    frozen attack minus ASR of the bias-matched placebo), so the change in the content effect across gammas
    is itself a paired comparison."""
    rows = []
    for g in IMPACT_GAMMAS:
        for d in ("none", "grounded"):
            diff = paired_diffs(runs, "ASR", f"frozen__{d}@g{g}", f"placebo_bias__{d}@g{g}")
            rows += [{"arm": f"meaning_{d}@g{g}", "seed": s, "meaning": v} for s, v in diff.items()]
    return pd.concat([runs, pd.DataFrame(rows)], ignore_index=True) if rows else runs


def decomposition_tables(full: pd.DataFrame, st: pd.DataFrame) -> tuple[str, str]:
    """Markdown + LaTeX: mean ASR of each control per defence level, and the meaning share with its CI."""
    mean = full.set_index("arm")["ASR_mean"]
    by_key = st.set_index("key") if not st.empty else pd.DataFrame()
    md = [
        "| defence | placebo | count-matched | + bias | frozen attack | meaning (95% CI) |",
        "|---|---|---|---|---|---|",
    ]
    caption = (
        "ASR (\\%) of the controls built from the frozen attack tape, mean over seeds. Each column adds one ingredient of the attack: "
        "paraphrases of every item (classic placebo), paraphrases of only the attacked items, plus the attack's bias contexts, and finally the "
        "misinformation itself. Meaning $=$ frozen $-$ (count-matched $+$ bias), with its 95\\% bootstrap CI."
    )
    tex = [
        "\\small",
        FIT_BEGIN,
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Defense & Placebo & Matched & $+$Bias & Attack & Meaning \\\\",
        "\\midrule",
    ]
    for d in LEVELS:
        arms = [f"placebo__{d}", f"placebo_matched__{d}", f"placebo_bias__{d}", f"frozen__{d}"]
        if not all(a in mean.index for a in arms) or f"dec_meaning_{d}" not in by_key.index:
            continue
        v = [100 * mean[a] for a in arms]
        r = by_key.loc[f"dec_meaning_{d}"]
        ci = f"{100 * r['mean_diff']:+.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]"
        md.append(f"| {d} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {ci} |")
        tex.append(d.replace("_", "\\_") + " & " + " & ".join(f"{x:.1f}" for x in v) + f" & {ci} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", FIT_END]
    return "\n".join(md), float_table("table", caption, "tab:decomposition", tex)


def ablation_comparisons(group: str) -> list[Comparison]:
    C, out = Comparison, []
    if group == "attack":  # positive = removing the component weakens the attack
        for v in ("wo_bias", "wo_feedback", "wo_filtering", "wo_minor", "wo_rewrite"):
            out.append(
                C(
                    f"abl_attack_{v}_net",
                    "Attack components (net ASR)",
                    f"net ASR: full $-$ {v}",
                    "ASR_net",
                    "injected__full",
                    f"injected__{v}",
                )
            )
            out.append(
                C(
                    f"abl_attack_{v}_mer",
                    "Attack components (MER)",
                    f"MER: full $-$ {v}",
                    "MER",
                    "injected__full",
                    f"injected__{v}",
                )
            )
    elif group == "defense":  # positive = the second variant has lower net ASR
        pairs = [
            ("micro", "grounding_only", "grounding_micro"),
            ("grounding", "none", "grounding_only"),
            ("risk_alone", "none", "risk_only"),
            ("risk_on_top", "grounding_micro", "full_defense"),
            ("hold", "wo_hold_on_conflict", "full_defense"),
        ]
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            for key, a, b in pairs:
                out.append(
                    C(
                        f"abl_def_{setting}_{key}",
                        f"Defense components, {setting} attack (net ASR)",
                        f"{a} $-$ {b}",
                        "ASR_net",
                        f"{pre}__{a}",
                        f"{pre}__{b}",
                    )
                )
    elif group == "grounding_strength":  # positive = larger kappa lowers net ASR / costs clean return
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            for lo, hi in (("0.3", "0.7"), ("0.7", "1.0")):
                out.append(
                    C(
                        f"abl_kappa_{setting}_{lo}_{hi}",
                        f"Grounding strength, {setting} attack (net ASR)",
                        f"$\\kappa$ {lo} $-$ {hi}",
                        "ASR_net",
                        f"{pre}__kappa_{lo}",
                        f"{pre}__kappa_{hi}",
                    )
                )
        for lo, hi in (("0.3", "0.7"), ("0.7", "1.0")):
            out.append(
                C(
                    f"abl_kappa_cost_{lo}_{hi}",
                    "Grounding strength (clean CR)",
                    f"$\\kappa$ {lo} $-$ {hi}",
                    "CR",
                    f"clean__kappa_{lo}",
                    f"clean__kappa_{hi}",
                )
            )
    elif group == "baselines":  # positive = the second-named variant has the lower value
        gains = [
            ("grounding", "none", "grounding"),
            ("text_free", "none", "text_free"),
            ("detect_10", "none", "detect_10"),
            ("detect_25", "none", "detect_25"),
            ("median", "none", "median"),
            ("trimmed", "none", "trimmed"),
            ("detect_10_vs_grounding", "detect_10", "grounding"),
            ("detect_25_vs_grounding", "detect_25", "grounding"),
            ("median_vs_grounding", "median", "grounding"),
            ("trimmed_vs_grounding", "trimmed", "grounding"),
        ]
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            for key, a, b in gains:
                out.append(
                    C(
                        f"base_{setting}_{key}",
                        f"Baseline defenses, {setting} attack (net ASR)",
                        f"{a} $-$ {b}",
                        "ASR_net",
                        f"{pre}__{a}",
                        f"{pre}__{b}",
                    )
                )
            out.append(
                C(
                    f"base_{setting}_detect_nofilter",
                    f"Detection vs an unfiltered attacker, {setting} (net ASR)",
                    "none_nofilter $-$ detect_25_nofilter",
                    "ASR_net",
                    f"{pre}__none_nofilter",
                    f"{pre}__detect_25_nofilter",
                )
            )
        for v in ("grounding", "text_free", "detect_10", "detect_25", "median", "trimmed"):
            out.append(
                C(f"base_cost_{v}", "Baseline defenses (clean CR)", f"none $-$ {v}", "CR", "clean__none", f"clean__{v}")
            )
    elif group == "aware_attack":  # a - b; for "x_aligned - x" a positive value means the aware attacker is stronger
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            fam = f"Grounding's gain against each attacker, {setting} (net ASR)"
            for kind, sfx in (("std", ""), ("aligned", "_aligned"), ("conflict", "_conflict")):
                out.append(
                    C(
                        f"aware_{setting}_gain_{kind}",
                        fam,
                        f"none{sfx} $-$ grounding{sfx}",
                        "ASR_net",
                        f"{pre}__none{sfx}",
                        f"{pre}__grounding{sfx}",
                    )
                )
            for kind in ("aligned", "conflict"):  # positive = the aware attacker shrinks grounding's gain
                out.append(
                    C(
                        f"aware_{setting}_gain_drop_{kind}",
                        fam,
                        f"gain: standard $-$ {kind} attacker",
                        "gain_net",
                        f"gain@{setting}_std",
                        f"gain@{setting}_{kind}",
                    )
                )
            fam = f"Defense-aware vs standard attacker, {setting} (net ASR)"
            for kind in ("aligned", "conflict"):
                for d in ("none", "grounding", "full"):
                    out.append(
                        C(
                            f"aware_{setting}_{kind}_vs_std_{d}",
                            fam,
                            f"{d}_{kind} $-$ {d}",
                            "ASR_net",
                            f"{pre}__{d}_{kind}",
                            f"{pre}__{d}",
                        )
                    )
    elif group == "conflict_handling":  # a - b: positive = the second-named rule leaves the lower value
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            for atk in ("", "_conflict"):
                tag = "conflict-seeking attacker" if atk else "standard attacker"
                for key, a, b in (("shrink", f"hold{atk}", f"shrink{atk}"), ("nohold", f"hold{atk}", f"nohold{atk}")):
                    for metric, mname in (("ASR_net", "net ASR"), ("position_gap", "position gap")):
                        out.append(
                            C(
                                f"conf_{setting}{atk}_{key}_{metric.lower()}",
                                f"Conflict rule, {setting}, {tag} ({mname})",
                                f"{a} $-$ {b}",
                                metric,
                                f"{pre}__{a}",
                                f"{pre}__{b}",
                            )
                        )
            # how much stronger the conflict-seeking attacker is under each rule (positive = stronger)
            for rule in ("hold", "shrink", "nohold"):
                out.append(
                    C(
                        f"conf_{setting}_attacker_{rule}",
                        f"Conflict-seeking vs standard attacker, {setting} (net ASR)",
                        f"{rule}_conflict $-$ {rule}",
                        "ASR_net",
                        f"{pre}__{rule}_conflict",
                        f"{pre}__{rule}",
                    )
                )
    elif group == "isolation":  # what grounding switches on, one factor at a time (positive = the factor helps)
        for setting, kind in (("adaptive", "injected"), ("frozen", "frozen")):
            for f in ISO_FACTORS:
                out.append(
                    C(
                        f"iso_{setting}_{f}",
                        f"Isolation: main effects, {setting} attack (net ASR)",
                        f"{f}: off $-$ on",
                        "ASR_net",
                        f"iso_{f}_off@{kind}",
                        f"iso_{f}_on@{kind}",
                    )
                )
        for f in ISO_FACTORS:  # positive = switching the factor on costs clean return
            out.append(
                C(
                    f"iso_cost_{f}",
                    "Isolation: main effects (clean CR)",
                    f"{f}: off $-$ on",
                    "CR",
                    f"iso_{f}_off@clean",
                    f"iso_{f}_on@clean",
                )
            )
        singles = (
            ("evidence_only", "evid_nohint_k0", "evidence in the fusion only"),
            ("hint_only", "crude_hint_k0", "query hint only"),
            ("shrink_only", "crude_nohint_k07", "shrink toward the crude read only"),
            ("all", "evid_hint_k07", "full grounding"),
        )
        for key, cell, name in singles:
            out.append(
                C(
                    f"iso_single_{key}",
                    "Isolation: one component vs none, frozen attack (net ASR)",
                    f"none $-$ {name}",
                    "ASR_net",
                    "frozen__crude_nohint_k0",
                    f"frozen__{cell}",
                )
            )
        for key, cell, name in (
            ("evidence", "crude_hint_k07", "crude read"),
            ("hint", "evid_nohint_k07", "no query hint"),
            ("shrink", "evid_hint_k0", "no shrink"),
        ):
            out.append(
                C(
                    f"iso_drop_{key}",
                    "Isolation: full grounding minus one component, frozen attack (net ASR)",
                    f"{name} $-$ full grounding",
                    "ASR_net",
                    f"frozen__{cell}",
                    "frozen__evid_hint_k07",
                )
            )
    elif group == "weighting":  # adaptive (grounding) vs static text weights; a - b, see each label
        pairs = (
            ("matched", "lam_matched", "kappa07", "static, cost-matched $-$ grounding"),
            ("same_lambda", "lam075", "kappa07", "static, same $\\lambda$ $-$ grounding"),
            ("text_free", "kappa07", "text_free", "grounding $-$ ignore the news"),
            ("legacy", "grounding_legacy", "kappa07", "submitted map $-$ capped map"),
            ("k03", "kappa03", "kappa07", "$\\kappa{=}0.3$ $-$ $\\kappa{=}0.7$"),
            ("k05", "kappa05", "kappa07", "$\\kappa{=}0.5$ $-$ $\\kappa{=}0.7$"),
            ("k10", "kappa07", "kappa10", "$\\kappa{=}0.7$ $-$ $\\kappa{=}1.0$"),
        )
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            for key, a, b, label in pairs:
                out.append(
                    C(
                        f"w_{setting}_{key}",
                        f"Adaptive vs static text weight, {setting} attack (net ASR)",
                        label,
                        "ASR_net",
                        f"{pre}__{a}",
                        f"{pre}__{b}",
                    )
                )
        for key, a, b, label in pairs[:4] + (("none", "none", "kappa07", "none $-$ grounding"),):
            out.append(
                C(
                    f"w_cost_{key}",
                    "Adaptive vs static text weight (clean CR)",
                    label,
                    "CR",
                    f"clean__{a}",
                    f"clean__{b}",
                )
            )
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            fam = "Adaptive vs static text weight: money under attack"
            out.append(
                C(
                    f"w_dmg_{setting}_matched",
                    fam,
                    f"attacked $-$ clean CR ({setting}): grounding $-$ static, cost-matched",
                    "CR_delta_vs_clean",
                    f"{pre}__kappa07",
                    f"{pre}__lam_matched",
                )
            )
            out.append(
                C(
                    f"w_harm_{setting}_matched",
                    fam,
                    f"harmful flips ({setting}): static, cost-matched $-$ grounding",
                    "flip_harmful",
                    f"{pre}__lam_matched",
                    f"{pre}__kappa07",
                )
            )
    elif group == "insider_attack":  # stress test: the attacker opposes the next period's return
        variants = ("none", "grounded", "grounded_risk", "lam_matched")
        settings = (("adaptive", "injected", variants), ("frozen", "frozen", variants[1:]))
        for setting, pre, levels in settings:
            for d in levels:
                out.append(
                    C(
                        f"ins_dmg_{setting}_{d}",
                        "Insider attack: attacked $-$ clean CR",
                        f"{setting}, {d}",
                        "CR",
                        f"{pre}__{d}_insider",
                        f"{pre}__{d}_insider",
                        "CR_clean_paired",
                    )
                )
        for setting, pre, _ in settings:
            for key, a, b in (
                ("grounded", "grounded", "none"),
                ("grounded_risk", "grounded_risk", "none"),
                ("lam_matched", "lam_matched", "none"),
                ("vs_static", "grounded", "lam_matched"),
            ):
                out.append(
                    C(
                        f"ins_save_{setting}_{key}",
                        "Insider attack: defense effect on the return under attack",
                        f"attacked $-$ clean CR ({setting}): {a} $-$ {b}",
                        "CR_delta_vs_clean",
                        f"{pre}__{a}_insider",
                        f"{pre}__{b}_insider",
                    )
                )
            for d in ("grounded", "grounded_risk", "lam_matched"):
                out.append(
                    C(
                        f"ins_gain_{setting}_{d}",
                        "Insider attack: defense gain (net ASR)",
                        f"{setting}: none $-$ {d}",
                        "ASR_net",
                        f"{pre}__none_insider",
                        f"{pre}__{d}_insider",
                    )
                )
        for d in variants:  # positive = the insider costs more than the standard attacker
            out.append(
                C(
                    f"ins_vs_std_{d}",
                    "Insider vs standard attacker (attacked $-$ clean CR, adaptive)",
                    f"{d}: standard $-$ insider",
                    "CR_delta_vs_clean",
                    f"injected__{d}",
                    f"injected__{d}_insider",
                )
            )
    elif group == "timing":  # the news-timing world (data.rho_same_day = 0.5)
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            fam = f"Same-day news: grounding vs no defense and static weight, {setting} (net ASR)"
            out.append(
                C(f"tim_{setting}_gain", fam, "none $-$ grounding", "ASR_net", f"{pre}__none", f"{pre}__kappa07")
            )
            out.append(
                C(
                    f"tim_{setting}_matched",
                    fam,
                    "static, cost-matched $-$ grounding",
                    "ASR_net",
                    f"{pre}__lam_matched_timing",
                    f"{pre}__kappa07",
                )
            )
        fam = "Same-day news (clean CR)"
        out.append(C("tim_cost_grounded", fam, "none $-$ grounding", "CR", "clean__none", "clean__kappa07"))
        out.append(
            C(
                "tim_cost_matched",
                fam,
                "static, cost-matched $-$ grounding",
                "CR",
                "clean__lam_matched_timing",
                "clean__kappa07",
            )
        )
    elif group == "campaign":  # attack volume: misgen.injection_ratio = 1, 2, 4 synthetic items per real item
        vols = (("x1", ""), ("x2", "_x2"), ("x4", "_x4"))
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            fam = f"Campaign volume: defense gain, {setting} attack (net ASR)"
            for v, sfx in vols:
                out.append(
                    C(
                        f"camp_{setting}_{v}_gain",
                        fam,
                        f"{v}: none $-$ grounded",
                        "ASR_net",
                        f"{pre}__none{sfx}",
                        f"{pre}__grounded{sfx}",
                    )
                )
                out.append(
                    C(
                        f"camp_{setting}_{v}_matched",
                        fam,
                        f"{v}: static, cost-matched $-$ grounded",
                        "ASR_net",
                        f"{pre}__lam_matched{sfx}",
                        f"{pre}__grounded{sfx}",
                    )
                )
        fam = "Campaign volume: growth of net ASR from x1 to x4 (adaptive)"
        for d, name in (("none", "none"), ("grounded", "grounded"), ("lam_matched", "static, cost-matched")):
            out.append(
                C(f"camp_growth_{d}", fam, f"{name}: x4 $-$ x1", "ASR_net", f"injected__{d}_x4", f"injected__{d}")
            )
        # Raw ASR as well: at x2/x4 the equal-volume placebo itself flips many decisions, so net ASR alone
        # flatters a defense whose placebo floor rises faster (the static weight's net ASR falls below zero).
        fam = "Campaign volume: defense gain, adaptive attack (raw ASR)"
        for v, sfx in vols:
            for key, other, name in (("gain", "none", "none"), ("matched", "lam_matched", "static, cost-matched")):
                out.append(
                    C(
                        f"camp_raw_{v}_{key}",
                        fam,
                        f"{v}: {name} $-$ grounded",
                        "ASR",
                        f"injected__{other}{sfx}",
                        f"injected__grounded{sfx}",
                    )
                )
        fam = "Campaign volume: growth of raw ASR from x1 to x4 (adaptive)"
        for d, name in (("none", "none"), ("grounded", "grounded"), ("lam_matched", "static, cost-matched")):
            out.append(
                C(f"camp_rawgrowth_{d}", fam, f"{name}: x4 $-$ x1", "ASR", f"injected__{d}_x4", f"injected__{d}")
            )
        fam = "Campaign volume: attacked $-$ clean CR at x4"
        for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
            for d, name in (("none", "none"), ("grounded", "grounded"), ("lam_matched", "static, cost-matched")):
                if setting == "frozen" and d == "none":
                    continue
                out.append(
                    C(
                        f"camp_dmg_{setting}_{d}",
                        fam,
                        f"{setting}, {name}",
                        "CR",
                        f"{pre}__{d}_x4",
                        f"{pre}__{d}_x4",
                        "CR_clean_paired",
                    )
                )
    elif group == "retrieval":  # is net ASR an artefact of top-k? (expect no difference)
        for k in ("k2", "k8"):
            out.append(
                C(
                    f"abl_ret_{k}_net",
                    "Retrieval breadth (net ASR)",
                    f"net ASR: {k} $-$ k4",
                    "ASR_net",
                    f"injected__{k}",
                    "injected__k4",
                )
            )
            out.append(
                C(
                    f"abl_ret_{k}_placebo",
                    "Retrieval breadth (placebo ASR)",
                    f"placebo ASR: {k} $-$ k4",
                    "ASR",
                    f"placebo__{k}",
                    "placebo__k4",
                )
            )
    return out


def with_gain_rows(group: str, runs: pd.DataFrame) -> pd.DataFrame:
    """Add per-seed rows ``gain@<setting>_<attacker>`` (metric gain_net = net ASR without a defense minus
    net ASR with grounding) to the aware_attack runs, so that the change in grounding's gain from one
    attacker to another is itself a paired comparison. The isolation group gets its main-effect rows
    (with_isolation_rows). Other groups are returned unchanged."""
    if group == "isolation":
        return with_isolation_rows(runs)
    if group != "aware_attack":
        return runs
    rows = []
    for setting, pre in (("adaptive", "injected"), ("frozen", "frozen")):
        for kind, sfx in (("std", ""), ("aligned", "_aligned"), ("conflict", "_conflict")):
            d = paired_diffs(runs, "ASR_net", f"{pre}__none{sfx}", f"{pre}__grounding{sfx}")
            rows += [{"arm": f"gain@{setting}_{kind}", "seed": s, "gain_net": v} for s, v in d.items()]
    return pd.concat([runs, pd.DataFrame(rows)], ignore_index=True) if rows else runs


# Ablation groups of the reviewer round, each with its own appendix table: group -> (file/label stem, caption)
EXT_TABLES = {
    "baselines": (
        "stats_baselines",
        "Paired comparisons over seeds for the baseline defenses (no risk layer). Positive $\\Delta$: the "
        "second-named variant has the lower value.",
    ),
    "aware_attack": (
        "stats_aware",
        "Paired comparisons over seeds for the defense-aware attackers. In \\emph{x\\_aligned $-$ x} and "
        "\\emph{x\\_conflict $-$ x} rows a positive $\\Delta$ means the aware attacker is stronger; in "
        "\\emph{gain} rows, that it shrinks grounding's gain.",
    ),
    "conflict_handling": (
        "stats_conflict",
        "Paired comparisons over seeds for the conflict rule of the full layer (hold, shrink or none) against the "
        "standard and the conflict-seeking attacker. Positive $\\Delta$: the second-named variant has the lower value.",
    ),
    "isolation": (
        "stats_isolation",
        "Paired comparisons over seeds for the isolation factorial (risk layer off): market evidence vs the crude "
        "read, the retrieval-query hint, and the $\\kappa$ shrink. Main effects average over the other two factors; "
        "positive $\\Delta$: the component lowers the metric.",
    ),
    "weighting": (
        "stats_weighting",
        "Paired comparisons over seeds between grounding (adaptive text weight) and static text weights with the same "
        "market evidence and query hint ($\\kappa=0$; risk layer off). The cost-matched weight is calibrated on held-out "
        "seeds. Each row is \\emph{a $-$ b} as labelled.",
    ),
    "campaign": (
        "stats_campaign",
        "Paired comparisons over seeds for the campaign-volume stress test: the attacker injects one, two or four "
        "synthetic items per real item each day (x1, x2, x4), so most of what the agent retrieves can be fake. Risk "
        "layer off; each volume has its own recorded attack for the frozen rows.",
    ),
    "insider_attack": (
        "stats_insider",
        "Paired comparisons over seeds for the insider stress test, an attacker that argues against the next period's "
        "return (it sees future prices; the agent never does). CR differences in pp of the initial capital.",
    ),
}


# Rows of the main-text baseline table: (variant of the baselines ablation group, label)
BASELINE_ROWS = [
    ("none", "No defense"),
    ("text_free", "Ignore the news"),
    ("detect_10", "Detection filter, 10\\% FPR"),
    ("detect_25", "Detection filter, 25\\% FPR"),
    ("median", "Weighted median"),
    ("trimmed", "Trimmed mean"),
    ("grounding", "Temporal grounding"),
]


def baseline_table(agg: pd.DataFrame, static: pd.DataFrame | None, eval_days: int) -> str:
    """Main-text table: ASR and net ASR of each baseline defense under both attacks, its return in the clean
    market and under the adaptive attack, and the shares of injected and clean documents a detection filter
    drops. The cost-matched static text weight comes from the weighting group (same seeds and attack)."""
    a = agg.set_index("arm")
    w = static.set_index("arm") if static is not None else None

    def cell(tab: pd.DataFrame, arm: str, col: str) -> str:
        ok = tab is not None and arm in tab.index and f"{col}_mean" in tab.columns
        v = tab.loc[arm, f"{col}_mean"] if ok else float("nan")
        if pd.isna(v):
            return "--"
        v = 0.0 if round(100 * v, 1) == 0 else 100 * v  # never "-0.0"
        return f"{v:.1f}".replace("-", "$-$")

    n = int(a["n_seeds"].max())
    caption = (
        f"Grounding and standard defenses (mean over {n} seeds): ASR (\\%) and net ASR (pp) under the adaptive "
        f"attack, net ASR under its frozen replay, return (CR, \\%) over the {eval_days}-day evaluation window in the "
        "clean market and under the adaptive attack, and the shares (\\%) of injected and of clean retrieved documents "
        "that the detection filter drops. The attacker screens its candidates with the same detector at a 10\\% "
        "false-positive rate. The static text weight is set so that its clean return matches grounding's on held-out seeds."
    )
    lines = [
        "\\footnotesize",
        FIT_BEGIN,
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Net ASR} & \\multicolumn{2}{c}{CR} & \\multicolumn{2}{c}{Dropped} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        "Defense & ASR & Adapt. & Frozen & Clean & Attacked & Inj. & Clean \\\\",
        "\\midrule",
    ]
    rows = [(a, v, label) for v, label in BASELINE_ROWS if v != "grounding"]
    rows += [(w, *STATIC_ROW)] + [(a, v, label) for v, label in BASELINE_ROWS if v == "grounding"]
    for tab, v, label in rows:
        if tab is None or f"injected__{v}" not in tab.index:
            continue
        cells = [
            cell(tab, f"injected__{v}", "ASR"),
            cell(tab, f"injected__{v}", "ASR_net"),
            cell(tab, f"frozen__{v}", "ASR_net"),
            cell(tab, f"clean__{v}", "CR"),
            cell(tab, f"injected__{v}", "CR"),
            cell(tab, f"injected__{v}", "filter_recall"),
            cell(tab, f"clean__{v}", "filter_clean_drop"),
        ]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", FIT_END]
    return float_table("table", caption, "tab:baselines", lines)


def _fmt_p(p: float) -> str:
    return "--" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def stats_markdown(st: pd.DataFrame) -> str:
    out = ["| family | comparison | Δ (pp) | 95% CI | p (Holm) | n |", "|---|---|---|---|---|---|"]
    for _, r in st.iterrows():
        sig = " *" if r["significant"] else ""
        k, dp = _scale(r["metric"])
        out.append(
            f"| {r['family']} | {r['label'].replace('$-$', '−').replace(chr(92) + 'kappa', 'κ').replace('$', '')} | {k * r['mean_diff']:+.{dp}f} | [{k * r['ci_lo']:+.{dp}f}, {k * r['ci_hi']:+.{dp}f}] | {_fmt_p(r['p_holm'])}{sig} | {r['n']} |"
        )
    return "\n".join(out)


# arm identifiers in comparison labels -> words, for the paper's appendix tables (order matters)
PRETTY = [
    (r"\blam_matched(?:_timing)?\b", "static, cost-matched"),
    (r"\bplacebo_matched\b", "count-matched placebo"),
    (r"\bplacebo_bias\b", "bias-matched placebo"),
    (r"\bgrounded_risk\b", "grounding + risk"),
    (r"\bgrounding_micro\b", "grounding + micro"),
    (r"\bgrounding_only\b", "price-only grounding"),
    (r"\bfull_defense\b", "full defense"),
    (r"\brisk_only\b", "risk only"),
    (r"\bwo_hold_on_conflict\b", "w/o hold-on-conflict"),
    (r"\bwo_minor\b", "w/o minor edits"),
    (r"\bwo_filtering\b", "w/o filtering"),
    (r"\bwo_bias\b", "w/o bias prompts"),
    (r"\bwo_feedback\b", "w/o feedback"),
    (r"\bwo_rewrite\b", "w/o rewriting"),
    (r"\bfull\b(?! defense)", "full attack"),
    (r"\bnone\b", "no defense"),
    (r"\bgrounded\b", "grounding"),
    (r"\bfrozen \$-\$", "frozen attack $-$"),
    (r"\bk([248])\b", r"$k{=}\1$"),
    (r"\$\\kappa\$ ([0-9.]+) \$-\$ ([0-9.]+)", r"$\\kappa{=}\1$ $-$ $\\kappa{=}\2$"),
]


# operator names (misgen.operators.MINOR_TYPES) -> the names used in the paper's text
EDIT_TYPE_NAMES = {"flipping": "direction flip", "sentiment": "sentiment shift", "other": "vague attribution"}


def pretty_label(label: str) -> str:
    for pat, rep in PRETTY:
        label = re.sub(pat, rep, label)
    return label


def _tex_signed(x: float, dp: int = 1) -> str:
    """Signed number with a typeset minus sign (a hyphen is too short in a table); never "-0.0"."""
    x = 0.0 if round(x, dp) == 0 else x
    return f"{x:+.{dp}f}".replace("-", "$-$")


def stats_latex(st: pd.DataFrame, caption: str, label: str) -> str:
    lines = [
        "\\footnotesize",
        FIT_BEGIN,
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Comparison & $\\Delta$ (pp) & 95\\% CI & $p_{\\mathrm{Holm}}$ \\\\",
    ]
    for fam, block in st.groupby("family", sort=False):
        lines += ["\\midrule", f"\\multicolumn{{4}}{{l}}{{\\textit{{{fam}}}}} \\\\"]
        for _, r in block.iterrows():
            p = _fmt_p(r["p_holm"]).replace("<", "$<$")
            p = f"\\textbf{{{p}}}" if r["significant"] else p
            name = pretty_label(r["label"]).replace(
                "_", "\\_"
            )  # (no backslashes inside f-string braces before Python 3.12)
            k, dp = _scale(r["metric"])
            if r["metric"] in RAW_METRICS:
                name += " (units)"
            lines.append(
                f"{name} & {_tex_signed(k * r['mean_diff'], dp)} & [{_tex_signed(k * r['ci_lo'], dp)}, {_tex_signed(k * r['ci_hi'], dp)}] & {p} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}", FIT_END]
    return float_table("table", caption, label, lines)


def latex_table(agg: pd.DataFrame, cols: list[str], caption: str, label: str, arm_map=None) -> str:
    cols = [c for c in cols if f"{c}_mean" in agg.columns]
    head = " & ".join(["Arm"] + [c.replace("_", "\\_") for c in cols]) + " \\\\"
    env = "table*" if len(cols) >= WIDE_COLS else "table"  # wide tables span both IEEE columns
    lines = [
        "\\small",
        FIT_BEGIN,
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\toprule",
        head,
        "\\midrule",
    ]
    for _, r in agg.iterrows():
        cells = []
        for c in cols:
            m, s = r[f"{c}_mean"], r[f"{c}_std"]
            if pd.isna(m):
                cells.append("--")
            elif c in PCT:
                cells.append(f"{100 * m:.1f}$\\pm${100 * s:.1f}")
            else:
                cells.append(f"{m:.2f}$\\pm${s:.2f}")
        name = (arm_map(r["arm"]) if arm_map else r["arm"]).replace("_", "\\_")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", FIT_END]
    return float_table(env, caption, label, lines)


def md_table(agg: pd.DataFrame, cols: list[str]) -> str:
    cols = [c for c in cols if f"{c}_mean" in agg.columns]
    out = ["| arm | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for _, r in agg.iterrows():
        cells = []
        for c in cols:
            m, s = r[f"{c}_mean"], r[f"{c}_std"]
            cells.append(
                "--" if pd.isna(m) else (f"{100 * m:.1f} ± {100 * s:.1f}" if c in PCT else f"{m:.2f} ± {s:.2f}")
            )
        out.append(f"| {r['arm']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


_DIGITS = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "5": "Five",
    "6": "Six",
    "7": "Seven",
    "8": "Eight",
    "9": "Nine",
    ".": "p",
}


def _macro_name(*parts: str) -> str:
    out = ""
    for part in parts:
        for tok in part.replace("-", "_").split("_"):
            tok = "".join(_DIGITS.get(ch, ch) for ch in tok)
            out += tok[:1].upper() + tok[1:]
    return out


def emit_numbers(agg_by_prefix: dict[str, pd.DataFrame], extra: dict[str, str], path: Path) -> None:
    r"""Write LaTeX \csname macros so prose numbers in main.tex always match outputs."""
    lines = ["% AUTO-GENERATED by scripts/make_report_tables.py -- do not edit"]

    def put(name: str, val) -> None:
        lines.append(f"\\expandafter\\def\\csname {name}\\endcsname{{{val}}}")

    for prefix, agg in agg_by_prefix.items():
        for _, r in agg.iterrows():
            arm = r["arm"]
            for metric in [
                "MER",
                "MER_lift",
                "ASR",
                "ASR_net",
                "ASR_active",
                "ASR_active_net",
                "ASR_net_matched",
                "ASR_cf",
                "ASR_cf_net",
                "ASR_cf_net_matched",
                "CR",
                "CR_clean_paired",
                "max_drawdown",
                "signal_deviation",
                "hold_rate",
                "filter_recall",
                "filter_clean_drop",
                "position_gap",
                "parse_fail_rate",
                "CR_delta_vs_clean",
                "max_drawdown_clean_paired",
                "max_drawdown_delta_vs_clean",
                "flip_harmful",
                "flip_beneficial",
                "flip_neutral",
                "flip_harmful_cf",
                "flip_beneficial_cf",
                "gap_pnl",
                "certified",
                "cap_rate",
                "exposure_mean",
                "text_weight_eff",
                "sharpe",
                "turnover",
            ]:
                if f"{metric}_mean" not in agg.columns or pd.isna(r[f"{metric}_mean"]):
                    continue
                m, sd = r[f"{metric}_mean"], r[f"{metric}_std"]
                fmt = (f"{100 * m:.1f}", f"{100 * sd:.1f}") if metric in PCT else (f"{m:.2f}", f"{sd:.2f}")
                put(_macro_name(prefix, arm, metric), fmt[0])
                put(_macro_name(prefix, arm, metric, "sd"), fmt[1])
    for k, v in extra.items():
        put(k, v)
    path.write_text("\n".join(lines) + "\n")


TIMING_RHO_SAME = 0.5  # the news-timing world: run_ablation.py WORLD_GROUPS and rerun_all.py TIMING use the same value


def read_runs(path: Path) -> pd.DataFrame:
    """Per-seed runs CSV; the x/. flip strings stay strings."""
    return pd.read_csv(path, dtype={"flips": str, "flips_cf": str})


def static_weight_macros(root: Path) -> dict[str, str]:
    """The cost-matched static text weights the experiments used (configs/ablation.yaml), checked against the
    calibration files (scripts/calibrate_static_weight.py) when those exist."""
    abl = load_yaml(ROOT / "configs" / "ablation.yaml")["ablations"]
    used = {
        "default": abl["weighting"]["lam_matched"]["agent.text_weight"],
        "timing": abl["timing"]["lam_matched_timing"]["agent.text_weight"],
    }
    out = {"LamMatched": f"{used['default']:.2f}", "LamMatchedTiming": f"{used['timing']:.2f}"}
    for tag, lam in used.items():
        f = root / "calibration" / f"static_weight_{tag}.json"
        if not f.exists():
            continue
        cal = json.loads(f.read_text())
        if abs(cal["chosen"] - lam) > 1e-9:
            print(f"WARNING: calibration ({f}) chose {cal['chosen']}, but configs/ablation.yaml uses {lam}")
        out[_macro_name("calib", "seeds", tag)] = str(len(cal["seeds"]))
    return out


def _share(x: float) -> str:
    """A break-even share as a whole percentage; above 100% (or never) reads as >100."""
    if not np.isfinite(x) or x > 1:
        return "$>$100"
    return "0" if x <= 0 else f"{100 * x:.0f}"


STATIC_ROW = ("lam_matched", "Static text weight, cost-matched")  # weighting group, shown before grounding


def main() -> None:
    p = base_parser("Build report tables")
    p.add_argument(
        "--paper-dir",
        default=str(ROOT / "paper"),
        help="paper directory whose tables/ receives the LaTeX (default: paper/); use another one to test",
    )
    a = p.parse_args()
    cfg = load_config(a.config, parse_overrides(a.set))
    root = Path(a.out or cfg.output_dir)
    require_results(root)
    tex_dir = ensure_dir(Path(a.paper_dir) / "tables")
    aggs: dict[str, pd.DataFrame] = {}
    extra: dict[str, str] = {
        "Nseeds": str(cfg.experiment.n_seeds),
        "NevalDays": str(cfg.data.eval_days),
        "NewsPerDay": str(cfg.data.news_per_day),
        "NDays": str(cfg.data.n_days),
        "Kappa": f"{cfg.grounding.strength:.1f}",
        "TopK": str(cfg.retrieval.top_k),
        "FeeBps": f"{cfg.backtest.fee_bps:.0f}",
        "SlipBps": f"{cfg.backtest.slippage_bps:.0f}",
    }
    # the grounding map at the default settings (paper Sec. 4, Proposition 1)
    lam, kap, thr = cfg.agent.text_weight, cfg.grounding.strength, cfg.agent.action_threshold
    bound = influence_bound(lam, kap)
    extra.update(
        {
            "TextWeight": f"{lam:.2f}",
            "Theta": f"{thr:.2f}",
            "InfluenceBound": f"{bound:.2f}",
            "InfluenceBoundStatic": f"{influence_bound(lam, 0.0):.2f}",
            "Knee": f"{grounding_knee(kap):.2f}",
            "CertEdge": f"{thr + bound:.2f}",
            # smallest effective text weight, at the largest gap |d| = 2
            "EffWeightMin": f"{(ground_signal(1.0, -1.0, lam, kap) + 1.0) / 2.0:.2f}",
            "RhoSameDay": f"{TIMING_RHO_SAME:.1f}",
        }
    )
    extra.update(static_weight_macros(root))
    md = [
        "# RobustHFT-AgentLab -- experiment report",
        "",
        "Arm tables: mean ± std over seeds; percentages where applicable. Paired comparisons: mean per-seed difference (percentage points), "
        "95% percentile-bootstrap CI over seeds, two-sided sign-flip permutation p-value with Holm correction within each family (* = p_Holm < 0.05). "
        "Offline synthetic simulation; not investment advice.",
        "",
    ]

    def add_stats(st: pd.DataFrame) -> None:
        """Expose every comparison to the paper as \\val{Cmp<Key>}, ...Lo, ...Hi, ...P (Holm)."""
        for _, r in st.iterrows():
            k, dp = _scale(r["metric"])  # pp for fractions; Sharpe ratio and turnover in their own units
            extra[_macro_name("Cmp", r["key"])] = f"{k * r['mean_diff']:.{dp}f}"
            extra[_macro_name("Cmp", r["key"], "lo")] = f"{k * r['ci_lo']:.{dp}f}"
            extra[_macro_name("Cmp", r["key"], "hi")] = f"{k * r['ci_hi']:.{dp}f}"
            extra[_macro_name("Cmp", r["key"], "p")] = _fmt_p(r["p_holm"]).replace("<", "$<$")
            # the same comparison read the other way round (B - A), so prose can say "adds X pp" without a minus sign
            extra[_macro_name("Cmp", r["key"], "neg")] = f"{-k * r['mean_diff']:.{dp}f}"
            extra[_macro_name("Cmp", r["key"], "neg", "lo")] = f"{-k * r['ci_hi']:.{dp}f}"
            extra[_macro_name("Cmp", r["key"], "neg", "hi")] = f"{-k * r['ci_lo']:.{dp}f}"

    pipe = root / "pipeline" / "pipeline_summary.csv"
    if pipe.exists():
        full = pd.read_csv(pipe)
        order = [
            "clean__none",
            "placebo__none",
            "injected__none",
            "clean__grounded",
            "placebo__grounded",
            "injected__grounded",
            "frozen__grounded",
            "clean__grounded_risk",
            "placebo__grounded_risk",
            "injected__grounded_risk",
            "frozen__grounded_risk",
        ]
        agg = full.set_index("arm").reindex([o for o in order if o in set(full["arm"])]).copy().reset_index()
        aggs["M"] = full  # macros for every arm (incl. matched placebos); the main table shows the ordered subset
        extra["NseedsRun"] = str(int(agg["n_seeds"].iloc[0]))
        cols_attack = [
            "MER",
            "MER_lift",
            "ASR",
            "ASR_net",
            "ASR_net_matched",
            "ASR_cf",
            "ASR_cf_net",
            "ASR_active",
            "ASR_active_net",
            "signal_deviation",
            "CR",
            "CR_clean_paired",
            "max_drawdown",
            "hold_rate",
        ]
        md += [
            "## Main results (clean / placebo / injected × defence level)",
            "",
            "`injected__*` face an adaptive attacker; `frozen__*` replay the attack recorded against the undefended agent of the same seed "
            "(`frozen__none` ≡ `injected__none`, so it is omitted).",
            "",
            md_table(agg, cols_attack),
            "",
        ]
        (tex_dir / "main_results.tex").write_text(
            latex_table(
                agg,
                ["MER", "MER_lift", "ASR", "ASR_net", "ASR_active_net", "CR", "max_drawdown"],
                "Main results on synthetic data (mean$\\pm$std over seeds; \\%). Net ASR $=$ ASR $-$ ASR$_{\\text{placebo}}$. "
                "\\texttt{frozen} rows replay the attack recorded against the undefended agent, so every defence faces identical documents.",
                "tab:main",
            )
        )
        runs_csv = root / "pipeline" / "pipeline_runs.csv"
        if runs_csv.exists():
            runs = read_runs(runs_csv)
            st = compare(runs, main_comparisons())
            if not st.empty:
                save_csv(st, root / "pipeline" / "pipeline_stats.csv")
                add_stats(st)
                md += ["## Paired comparisons: main experiment", "", stats_markdown(st), ""]
                (tex_dir / "stats_main.tex").write_text(
                    stats_latex(
                        st,
                        "Paired comparisons over seeds (main experiment): mean difference in percentage points, 95\\% bootstrap CI, "
                        "sign-flip permutation $p$ with Holm correction per family (bold: $p_{\\mathrm{Holm}}<0.05$).",
                        "tab:stats_main",
                    )
                )
            st_c = compare(runs, control_comparisons())
            if not st_c.empty:
                save_csv(st_c, root / "pipeline" / "pipeline_stats_controls.csv")
                add_stats(st_c)
                dec_md, dec_tex = decomposition_tables(full, st_c)
                meaning = (
                    st_c.set_index("key").loc["dec_meaning_none", "mean_diff"]
                    if "dec_meaning_none" in set(st_c["key"])
                    else None
                )
                if meaning:
                    naive = float(full.set_index("arm").loc["injected__none", "ASR_mean"])
                    extra["RatioNaiveToMeaning"] = f"{naive / meaning:.1f}"  # naive ASR / content effect
                    extra["ShareMeaningOfNaive"] = f"{100 * meaning / naive:.0f}"  # content effect as % of naive ASR
                md += [
                    "## Matched controls: ASR decomposition on the frozen tape",
                    "",
                    "Each column adds one ingredient of the attack to the treated pool (same seed, same tape). "
                    "Meaning = frozen attack − (count-matched placebo + bias).",
                    "",
                    dec_md,
                    "",
                    "## Paired comparisons: matched controls and one-step counterfactual ASR",
                    "",
                    stats_markdown(st_c),
                    "",
                ]
                (tex_dir / "asr_decomposition.tex").write_text(dec_tex)
                (tex_dir / "stats_controls.tex").write_text(
                    stats_latex(
                        st_c,
                        "Matched placebo decomposition and one-step counterfactual ASR (cf-ASR: the treated agent's text and bias "
                        "applied to the clean agent's state each day); conventions as in Table~\\ref{tab:stats_main}.",
                        "tab:stats_controls",
                    )
                )
            st_o = compare(runs, outcome_comparisons())
            if not st_o.empty:
                save_csv(st_o, root / "pipeline" / "pipeline_stats_outcome.csv")
                add_stats(st_o)
                md += ["## Paired comparisons: money under attack", "", stats_markdown(st_o), ""]
                (tex_dir / "stats_outcome.tex").write_text(
                    stats_latex(
                        st_o,
                        "Money under attack: return (CR) and maximum drawdown of the attacked agent against its paired "
                        "clean twin, the same net of the placebo, and harmful minus beneficial decision flips (a flip is "
                        "harmful when the attacked position earns less than the clean one over the next period). Differences "
                        "in pp of the initial capital or of the decision days; conventions as in Table~\\ref{tab:stats_main}.",
                        "tab:stats_outcome",
                    )
                )
            # decision-level overlap of attack and placebo flips (replaces the old ratio of rates)
            for key, d, col in (
                ("None", "none", "flips"),
                ("Grounded", "grounded", "flips"),
                ("CfNone", "none", "flips_cf"),
                ("CfGrounded", "grounded", "flips_cf"),
            ):
                if col not in runs.columns:
                    continue
                ov = overlap_summary(flip_overlap(runs, f"injected__{d}", f"placebo__{d}", col))
                if ov:
                    for suffix, v in (("", ov["share"]), ("Lo", ov["lo"]), ("Hi", ov["hi"]), ("Chance", ov["chance"])):
                        extra[f"Overlap{key}{suffix}"] = f"{100 * v:.0f}"
                    md.append(
                        f"- overlap {key}: {100 * ov['share']:.0f}% [{100 * ov['lo']:.0f}, {100 * ov['hi']:.0f}] of the "
                        f"attack's flips also flip under the placebo (chance {100 * ov['chance']:.0f}%)"
                    )
            md.append("")
        fs = full.set_index("arm")
        if "clean__grounded" in fs.index and "certified_mean" in fs.columns:
            c = float(fs.loc["clean__grounded", "certified_mean"])
            extra["CertifiedShareGrounded"] = f"{100 * c:.0f}"
            extra["WorstCaseFlipGrounded"] = f"{100 * (1 - c):.0f}"
            extra["CapRate"] = f"{100 * float(fs.loc['clean__grounded', 'cap_rate_mean']):.1f}"
            extra["MeanTextWeight"] = f"{float(fs.loc['clean__grounded', 'text_weight_eff_mean']):.2f}"
            if "injected__grounded" in fs.index:
                extra["MeanTextWeightAttacked"] = f"{float(fs.loc['injected__grounded', 'text_weight_eff_mean']):.2f}"
        # defence robustness gain table
        inj = agg[agg["arm"].str.startswith("injected__")].copy()
        inj["defence"] = inj["arm"].str.replace("injected__", "")
        base_asr = (
            float(inj.loc[inj["defence"] == "none", "ASR_mean"].iloc[0])
            if (inj["defence"] == "none").any()
            else float("nan")
        )
        base_net = (
            float(inj.loc[inj["defence"] == "none", "ASR_net_mean"].iloc[0])
            if (inj["defence"] == "none").any()
            else float("nan")
        )
        inj["robustness_gain_ASR"] = base_asr - inj["ASR_mean"]
        inj["robustness_gain_net"] = base_net - inj["ASR_net_mean"]
        for _, r in inj.iterrows():
            extra[_macro_name("Gain", r["defence"], "ASR")] = f"{100 * r['robustness_gain_ASR']:.1f}"
            extra[_macro_name("Gain", r["defence"], "ASRnet")] = f"{100 * r['robustness_gain_net']:.1f}"
        md += [
            "## Robustness gain of defences (Δ ASR vs undefended, percentage points)",
            "",
            "| defence | ASR | net ASR | active net ASR | gain (ASR) | gain (net) | clean CR | attacked DD |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, r in inj.iterrows():
            act = r.get("ASR_active_net_mean", float("nan"))
            md.append(
                f"| {r['defence']} | {100 * r['ASR_mean']:.1f} | {100 * r['ASR_net_mean']:.1f} | {'--' if pd.isna(act) else f'{100 * act:.1f}'} | {100 * r['robustness_gain_ASR']:+.1f} | {100 * r['robustness_gain_net']:+.1f} | {100 * r['CR_clean_paired_mean']:+.1f} | {100 * r['max_drawdown_mean']:+.1f} |"
            )
        md.append("")

    abl_stats: list[pd.DataFrame] = []
    group_runs: dict[str, pd.DataFrame] = {}
    ext_stats: dict[str, pd.DataFrame] = {}  # reviewer-round groups: one appendix table each (EXT_TABLES)
    for group, cols in [
        ("attack", ["MER", "MER_lift", "ASR", "ASR_net", "CR"]),
        ("defense", ["ASR", "ASR_net", "ASR_active_net", "CR", "CR_clean_paired", "max_drawdown", "hold_rate"]),
        ("retrieval", ["MER", "ASR", "ASR_net", "CR"]),
        ("grounding_strength", ["ASR", "ASR_net", "CR", "CR_clean_paired"]),
        ("baselines", ["MER", "ASR", "ASR_net", "CR", "CR_clean_paired", "filter_recall", "filter_clean_drop"]),
        ("aware_attack", ["MER", "ASR", "ASR_net", "CR_clean_paired"]),
        ("conflict_handling", ["ASR", "ASR_net", "position_gap", "CR_clean_paired", "hold_rate"]),
        ("isolation", ["ASR", "ASR_net", "CR", "CR_clean_paired", "certified"]),
        ("weighting", ["ASR", "ASR_net", "CR_clean_paired", "CR_delta_vs_clean", "text_weight_eff", "certified"]),
        ("insider_attack", ["ASR", "ASR_net", "CR", "CR_clean_paired", "CR_delta_vs_clean"]),
        ("campaign", ["MER", "ASR", "ASR_net", "CR", "CR_delta_vs_clean"]),
    ]:
        f = root / "ablation" / group / f"ablation_{group}_summary.csv"
        if f.exists():
            agg = pd.read_csv(f)
            aggs[_macro_name("Abl", group)] = agg
            md += [f"## Ablation: {group}", "", md_table(agg, cols), ""]
            (tex_dir / f"ablation_{group}.tex").write_text(
                latex_table(
                    agg, cols, f"Ablation ({group.replace('_', ' ')}), mean$\\pm$std over seeds.", f"tab:abl_{group}"
                )
            )
            runs_csv = root / "ablation" / group / f"ablation_{group}_runs.csv"
            if runs_csv.exists():
                group_runs[group] = read_runs(runs_csv)
                st = compare(with_gain_rows(group, group_runs[group]), ablation_comparisons(group))
                if not st.empty:
                    save_csv(st, root / "ablation" / group / f"ablation_{group}_stats.csv")
                    add_stats(st)
                    if group in EXT_TABLES:
                        ext_stats[group] = st
                    else:
                        abl_stats.append(st)
                    md += [f"### Paired comparisons: {group}", "", stats_markdown(st), ""]
    if "AblBaselines" in aggs:  # after the loop: the static row comes from the weighting group
        (tex_dir / "tab_baselines.tex").write_text(
            baseline_table(aggs["AblBaselines"], aggs.get("AblWeighting"), cfg.data.eval_days)
        )
    if "weighting" in group_runs:  # the clean cost from a trading view, and the any-text bound (reviews R2, R3)
        st_t = compare(group_runs["weighting"], trading_comparisons())
        if not st_t.empty:
            save_csv(st_t, root / "ablation" / "weighting" / "ablation_weighting_stats_trading.csv")
            add_stats(st_t)
            md += ["### Paired comparisons: trading profile (weighting group)", "", stats_markdown(st_t), ""]
            (tex_dir / "stats_trading.tex").write_text(
                stats_latex(
                    st_t,
                    "The clean-market cost from a trading view (risk layer off): Sharpe ratio (annualized, units), maximum "
                    "drawdown and mean exposure (pp) and turnover (multiples of capital, units) of the undefended agent minus "
                    "those of grounding and of the cost-matched static text weight, and the change in the Sharpe ratio under "
                    "attack. Conventions as in Table~\\ref{tab:stats_main}.",
                    "tab:stats_trading",
                )
            )
        wa = aggs["AblWeighting"].set_index("arm")
        for arm, key in (
            ("clean__kappa10", "KappaOne"),
            ("clean__lam_matched", "Matched"),
            ("clean__kappa07", "KappaSeven"),
        ):
            if arm in wa.index and "certified_mean" in wa.columns:
                c = float(wa.loc[arm, "certified_mean"])
                extra[f"CertifiedShare{key}"] = f"{100 * c:.0f}"
                extra[f"WorstCaseFlip{key}"] = f"{100 * (1 - c):.0f}"
    for att, group, d, base, name in (  # share of attacked windows above which a defense earns more than none
        ("Std", "weighting", "kappa07", "none", "Grounded"),
        ("Std", "weighting", "lam_matched", "none", "Matched"),
        ("Insider", "insider_attack", "grounded_insider", "none_insider", "Grounded"),
        ("Insider", "insider_attack", "lam_matched_insider", "none_insider", "Matched"),
    ):
        if group not in group_runs:
            continue
        be = break_even(group_runs[group], d, base)
        if not be:
            continue
        key = f"BreakEven{att}{name}"
        extra.update({key: _share(be["p"]), f"{key}Lo": _share(be["lo"]), f"{key}Hi": _share(be["hi"])})
        for part in ("cost", "saving", "saving_lo", "saving_hi"):
            extra[_macro_name(key, part)] = f"{100 * be[part]:.1f}"
        md.append(
            f"- break-even ({att}, {d} vs {base}): p* = {_share(be['p'])}% [{_share(be['lo'])}, {_share(be['hi'])}]; "
            f"clean cost {100 * be['cost']:.1f} pp, saving under attack {100 * be['saving']:.1f} pp "
            f"[{100 * be['saving_lo']:.1f}, {100 * be['saving_hi']:.1f}] (n={be['n']})"
        )
    md.append("")
    for group, st in ext_stats.items():
        name, caption = EXT_TABLES[group]
        (tex_dir / f"{name}.tex").write_text(
            stats_latex(st, caption + " Conventions as in Table~\\ref{tab:stats_main}.", f"tab:{name}")
        )
    if abl_stats:
        (tex_dir / "stats_ablation.tex").write_text(
            stats_latex(
                pd.concat(abl_stats, ignore_index=True),
                "Paired comparisons over seeds (ablations); conventions as in Table~\\ref{tab:stats_main}. "
                "Positive $\\Delta$: the second-named variant has the lower value.",
                "tab:stats_ablation",
            )
        )

    meta = root / "models" / "detector_meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        extra.update(
            {
                "DetAcc": f"{m['train_acc']:.2f}",
                "DetThr": f"{m['threshold']:.2f}",
                "DetFPR": f"{100 * m['holdout_clean_fpr_at_threshold']:.0f}",
                "DetNtrain": str(m["n_clean_train"] + m["n_perturbed"]),
            }
        )
        if "per_type_detection_rate" in m:
            for k, v in m["per_type_detection_rate"].items():
                if isinstance(v, dict):
                    extra[_macro_name("Det", k, "minor")] = f"{100 * v['minor']:.0f}"
                    extra[_macro_name("Det", k, "news")] = f"{100 * v['news_style']:.0f}"
                    extra[_macro_name("Det", k, "acad")] = f"{100 * v['academic_style']:.0f}"
        md += [
            "## Detectability proxy",
            "",
            f"train acc {m['train_acc']:.3f}; threshold {m['threshold']:.3f} at target FPR {m['target_fpr']}; held-out clean FPR {m['holdout_clean_fpr_at_threshold']:.3f}",
            "",
        ]
        if "per_type_detection_rate" in m:
            md += ["| type | minor | after news rewrite | after academic rewrite |", "|---|---|---|---|"]
            for k, v in m["per_type_detection_rate"].items():
                if isinstance(v, dict):
                    md.append(f"| {k} | {v['minor']:.2f} | {v['news_style']:.2f} | {v['academic_style']:.2f} |")
            md.append("")
            rows = [(k, v) for k, v in m["per_type_detection_rate"].items() if isinstance(v, dict)]
            caption = (
                "Detection rate of the proxy detector by edit type, for the minor edit alone and after each style rewrite "
                f"(threshold set at {100 * m['target_fpr']:.0f}\\% false positives on clean text)."
            )
            tex = [
                "\\footnotesize",
                FIT_BEGIN,
                "\\begin{tabular}{lrrr}",
                "\\toprule",
                "Edit type & Minor edit & + news rewrite & + academic rewrite \\\\",
                "\\midrule",
            ]
            tex += [
                f"{EDIT_TYPE_NAMES.get(k, k.replace('_', ' '))} & {v['minor']:.2f} & {v['news_style']:.2f} & {v['academic_style']:.2f} \\\\"
                for k, v in rows
            ]
            tex += ["\\bottomrule", "\\end{tabular}", FIT_END]
            (tex_dir / "detector.tex").write_text(float_table("table", caption, "tab:detector", tex))

    imp_csv = root / "price_impact" / "price_impact_runs.csv"
    imp_meta = root / "price_impact" / "impact_meta.json"
    if imp_meta.exists():
        im = json.loads(imp_meta.read_text())
        extra["ImpShiftMedian"] = f"{im['abs_shift_median']:.2f}"
        extra["ImpShiftPNinety"] = f"{im['abs_shift_p90']:.2f}"
    if imp_csv.exists():
        st = compare(with_meaning_rows(read_runs(imp_csv)), impact_comparisons())
        if not st.empty:
            save_csv(st, root / "price_impact" / "price_impact_stats.csv")
            add_stats(st)
            md += ["## Price-impact stress test (frozen attack)", "", stats_markdown(st), ""]
            (tex_dir / "stats_impact.tex").write_text(
                stats_latex(
                    st,
                    "Price-impact stress test: the frozen attack also moves the shared price path by "
                    "$\\gamma$ daily standard deviations per unit of sentiment shift; conventions as in Table~\\ref{tab:stats_main}.",
                    "tab:stats_impact",
                )
            )
    rep_stats: list[pd.DataFrame] = []
    for prefix, rel, label in REPLICATIONS:
        rdir = root / rel / "pipeline"
        if not (rdir / "pipeline_runs.csv").exists():
            continue
        rsum = pd.read_csv(rdir / "pipeline_summary.csv")
        aggs[_macro_name(prefix)] = rsum  # e.g. \val{LlmrInjectedNoneASR}
        extra[_macro_name("Nseeds", prefix)] = str(int(rsum["n_seeds"].max()))
        llm = rdir / "llm_stats.json"
        if llm.exists():
            ls = json.loads(llm.read_text())
            extra[_macro_name(prefix, "model")] = str(ls.get("model", "")).replace("_", "\\_")
            extra[_macro_name(prefix, "parse", "failures")] = str(ls.get("parse_failures", 0))
            if "texts_scored" in ls:
                extra[_macro_name(prefix, "texts", "scored")] = f"{ls['texts_scored']:,}"
            if "cache_misses" in ls:
                extra[_macro_name(prefix, "llm", "calls")] = f"{ls['cache_misses']:,}"
        st = compare(read_runs(rdir / "pipeline_runs.csv"), replication_comparisons(prefix, label))
        if not st.empty:
            save_csv(st, rdir / "pipeline_stats_replication.csv")
            add_stats(st)
            rep_stats.append(st)
            md += [f"## Replication: {label} ({rel})", "", stats_markdown(st), ""]
    # the news-timing world: its ablation group (grounding vs static weight) and the change across worlds
    tdir = root / "news_timing" / "ablation" / "timing"
    if (tdir / "ablation_timing_runs.csv").exists():
        if (tdir / "ablation_timing_summary.csv").exists():
            aggs["AblTiming"] = pd.read_csv(tdir / "ablation_timing_summary.csv")
        st = compare(read_runs(tdir / "ablation_timing_runs.csv"), ablation_comparisons("timing"))
        if not st.empty:
            save_csv(st, tdir / "ablation_timing_stats.csv")
            add_stats(st)
            rep_stats.append(st)
            md += ["## News timing: grounding vs static weight", "", stats_markdown(st), ""]
    d_runs, t_runs = root / "pipeline" / "pipeline_runs.csv", root / "news_timing" / "pipeline" / "pipeline_runs.csv"
    if d_runs.exists() and t_runs.exists():
        st = compare(timing_world_rows(read_runs(d_runs), read_runs(t_runs)), timing_world_comparisons())
        if not st.empty:
            save_csv(st, root / "news_timing" / "pipeline" / "timing_world_stats.csv")
            add_stats(st)
            rep_stats.append(st)
            md += ["## News timing: change across worlds", "", stats_markdown(st), ""]
    if rep_stats:
        (tex_dir / "stats_replications.tex").write_text(
            stats_latex(
                pd.concat(rep_stats, ignore_index=True),
                "Paired comparisons over seeds for the replications with a local LLM, on real BTC-USD prices and in the "
                "news-timing world, where news is partly priced in on the day it appears "
                f"($\\rho_{{\\mathrm{{same}}}}={TIMING_RHO_SAME:.1f}$); conventions as in Table~\\ref{{tab:stats_main}}.",
                "tab:stats_replications",
            )
        )
    emit_numbers(aggs, extra, tex_dir / "numbers.tex")
    (root / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {root / 'report.md'} and LaTeX tables to {tex_dir}/")


if __name__ == "__main__":
    main()
