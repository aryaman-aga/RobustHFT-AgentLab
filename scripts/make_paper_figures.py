#!/usr/bin/env python
"""Publication figures and compact tables for paper/main.tex.

Reads the per-seed run CSVs in outputs/ and recomputes every paired comparison with the
same definitions as scripts/make_report_tables.py, so the figures, the tables and the
\\val{} macros in the prose always agree.

Writes (vector PDF, embedded TrueType fonts, IEEE column 3.5 in / page 7.16 in):
  paper/figures/fig_decomposition.pdf  ASR split into pool noise, count, bias prompts, meaning
  paper/figures/fig_forest.pdf         paired effects of each defense component with 95% CIs
  paper/figures/fig_frontier.pdf       robustness-return frontier: static text weights vs grounding's kappa
  paper/figures/fig_generalization.pdf grounding's gain across readers, data, attackers and price impact
  paper/figures/fig_replay.pdf         seed-level case study (decisions, flips) under one recorded attack
  paper/tables/tab_main.tex            compact main-results table
  paper/tables/figmacros.tex           numbers quoted in the prose that only these figures compute
--paper-dir (default paper/) lets a test run write somewhere else.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import ROOT, base_parser, parse_overrides, require_results  # noqa: E402
from make_report_tables import (  # noqa: E402
    FIT_BEGIN,
    FIT_END,
    REPLICATIONS,
    ablation_comparisons,
    control_comparisons,
    float_table,
    impact_comparisons,
    main_comparisons,
    outcome_comparisons,
    read_runs,
    replication_comparisons,
    timing_world_comparisons,
    timing_world_rows,
    trading_comparisons,
    with_gain_rows,
    with_meaning_rows,
)

from rhal.config import load_config  # noqa: E402
from rhal.evaluation.stats import compare  # noqa: E402

# validated dataviz palette (light mode); see the dataviz reference palette
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
BUY, SELL, HOLD = "#2a78d6", "#e34948", "#898781"
FLIP = "#ec835a"  # status "serious": always paired with a label
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COL, PAGE = 3.5, 7.16  # IEEE column and text widths (in)
PAPER = ROOT / "paper"  # --paper-dir

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    }
)


def stats_for(root: Path) -> pd.DataFrame:
    """Every paired comparison (main, controls, outcomes, ablations, replications), recomputed from the run CSVs."""
    frames = []
    pipe = read_runs(root / "pipeline" / "pipeline_runs.csv")
    frames += [compare(pipe, main_comparisons()), compare(pipe, control_comparisons())]
    frames.append(compare(pipe, outcome_comparisons()))
    for group in (
        "attack",
        "defense",
        "retrieval",
        "grounding_strength",
        "baselines",
        "aware_attack",
        "conflict_handling",
        "isolation",
        "weighting",
        "insider_attack",
        "campaign",
    ):
        f = root / "ablation" / group / f"ablation_{group}_runs.csv"
        if f.exists():
            runs = read_runs(f)
            frames.append(compare(with_gain_rows(group, runs), ablation_comparisons(group)))
            if group == "weighting":
                frames.append(compare(runs, trading_comparisons()))
    imp = root / "price_impact" / "price_impact_runs.csv"
    if imp.exists():
        frames.append(compare(with_meaning_rows(read_runs(imp)), impact_comparisons()))
    for prefix, rel, label in REPLICATIONS:  # local-LLM, real-price and news-timing replications (own families)
        f = root / rel / "pipeline" / "pipeline_runs.csv"
        if f.exists():
            frames.append(compare(read_runs(f), replication_comparisons(prefix, label)))
    t = root / "news_timing" / "ablation" / "timing" / "ablation_timing_runs.csv"
    if t.exists():
        frames.append(compare(read_runs(t), ablation_comparisons("timing")))
    t = root / "news_timing" / "pipeline" / "pipeline_runs.csv"
    if t.exists():
        frames.append(compare(timing_world_rows(pipe, read_runs(t)), timing_world_comparisons()))
    return pd.concat(frames, ignore_index=True).set_index("key")


def pp(st: pd.DataFrame, key: str) -> tuple[float, float, float, bool]:
    r = st.loc[key]
    return 100 * r["mean_diff"], 100 * r["ci_lo"], 100 * r["ci_hi"], bool(r["significant"])


def save(fig, name: str) -> None:
    out = PAPER / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})  # no timestamp: identical data -> identical bytes
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
def fig_decomposition(summ: pd.DataFrame, st: pd.DataFrame) -> None:
    levels = [("none", "No defense"), ("grounded", "Grounding"), ("grounded_risk", "Grounding + risk")]
    parts = [
        ("Retrieval noise (placebo)", BLUE),
        ("Article count", ORANGE),
        ("Bias prompts", AQUA),
        ("Misinformation content", YELLOW),
    ]
    fig, ax = plt.subplots(figsize=(COL, 1.55))
    for row, (d, name) in enumerate(levels):
        y = len(levels) - 1 - row
        vals = [
            100 * summ.loc[f"placebo__{d}", "ASR_mean"],
            pp(st, f"dec_count_{d}")[0],
            pp(st, f"dec_bias_{d}")[0],
            pp(st, f"dec_meaning_{d}")[0],
        ]
        left = 0.0
        for (label, color), v in zip(parts, vals):
            w = max(v, 0.0)
            ax.barh(
                y,
                w,
                left=left,
                height=0.62,
                color=color,
                edgecolor="white",
                linewidth=0.8,
                label=label if row == 0 else None,
            )
            if w >= 2.6:
                ax.text(
                    left + w / 2,
                    y,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if color in (BLUE, ORANGE) else INK,
                )
            left += v  # signed: a tiny negative count component overlaps the placebo bar, so the bar ends at the ASR
        ax.text(left + 0.6, y, f"{100 * summ.loc[f'frozen__{d}', 'ASR_mean']:.1f}%", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(levels)), [n for _, n in reversed(levels)])
    ax.set_xlim(0, 46)
    ax.set_xlabel("Days with a flipped decision, ASR (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        frameon=False,
        handlelength=1.0,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    save(fig, "fig_decomposition.pdf")


def _forest(ax, rows: list[tuple[str, tuple]], title: str, xlabel: str) -> None:
    ys = np.arange(len(rows))[::-1]
    for y, (label, (m, lo, hi, sig)) in zip(ys, rows):
        ax.plot([lo, hi], [y, y], color=INK if sig else MUTED, linewidth=1.0, solid_capstyle="butt")
        ax.plot(
            m,
            y,
            marker="o",
            markersize=3.6,
            markerfacecolor=INK if sig else "white",
            markeredgecolor=INK if sig else MUTED,
            markeredgewidth=0.9,
        )
    ax.axvline(0, color=INK2, linewidth=0.6, linestyle=(0, (2, 2)))
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
    ax.set_xlabel(xlabel)


def fig_forest(st: pd.DataFrame) -> None:
    """Defense components only (the attack-component ablations are in the appendix tables). The three parts of
    grounding are main effects of the isolation factorial (risk layer off, averaged over the other two parts)."""
    has = lambda k: k in st.index  # noqa: E731
    iso = [
        ("Market evidence (vs crude read)", "evidence"),
        ("Retrieval-query hint", "hint"),
        (r"Adaptive text weight ($\kappa$)", "shrink"),
    ]
    # "+" rows add one component to the configuration above it, as in the ablation comparisons
    dfn = [
        ("+ microstructure proxies", "micro"),
        ("Risk layer alone", "risk_alone"),
        ("+ risk layer on grounding", "risk_on_top"),
        ("+ hold-on-conflict rule", "hold"),
    ]
    rows = []
    for name, f in iso:
        for setting in ("adaptive", "frozen"):
            if has(f"iso_{setting}_{f}"):
                rows.append((f"{name}, {setting}", pp(st, f"iso_{setting}_{f}")))
    if not rows:  # no isolation group: the submitted rows
        dfn.insert(0, ("Price-only grounding", "grounding"))
    for name, k in dfn:
        for setting in ("adaptive", "frozen"):
            if has(f"abl_def_{setting}_{k}"):
                rows.append((f"{name}, {setting}", pp(st, f"abl_def_{setting}_{k}")))
    fig, ax = plt.subplots(figsize=(COL, 0.4 + 0.155 * len(rows)))
    _forest(ax, rows, "", "Reduction in net ASR (pp)  →  more robust")
    save(fig, "fig_forest.pdf")


# (label, key) rows of the generalization figure; rows whose run is missing are skipped
GENERALIZATION = [
    ("Lexicon reader, adaptive", "gain_adaptive_grounded_net"),
    ("Lexicon reader, frozen", "gain_frozen_grounded_net"),
    ("LLM reader, adaptive", "llmr_gain_adaptive_grounded_net"),
    ("LLM reader, frozen", "llmr_gain_frozen_grounded_net"),
    ("LLM decider (prompt), adaptive", "llmd_gain_adaptive_grounded_net"),
    ("LLM decider (prompt), frozen", "llmd_gain_frozen_grounded_net"),
    ("BTC-USD prices, adaptive", "real_gain_adaptive_grounded_net"),
    ("BTC-USD prices, frozen", "real_gain_frozen_grounded_net"),
    ("Same-day news, adaptive", "timing_gain_adaptive_grounded_net"),
    ("Same-day news, frozen", "timing_gain_frozen_grounded_net"),
    ("Aligned attacker, adaptive", "aware_adaptive_gain_aligned"),
    ("Aligned attacker, frozen", "aware_frozen_gain_aligned"),
    ("Conflict-seeking attacker, adaptive", "aware_adaptive_gain_conflict"),
    ("Conflict-seeking attacker, frozen", "aware_frozen_gain_conflict"),
    ("Insider attacker, adaptive", "ins_gain_adaptive_grounded"),
    ("Insider attacker, frozen", "ins_gain_frozen_grounded"),
    (r"Campaign $\times$4, adaptive", "camp_adaptive_x4_gain"),
    (r"Campaign $\times$4, frozen", "camp_frozen_x4_gain"),
    (r"Price impact $\gamma=1$, frozen", "imp_gain_grounded_1.0"),
    (r"Price impact $\gamma=2$, frozen", "imp_gain_grounded_2.0"),
]


def fig_generalization(st: pd.DataFrame) -> None:
    """Grounding's reduction in net ASR in every setting we test (one column)."""
    rows = [(label, pp(st, key)) for label, key in GENERALIZATION if key in st.index]
    if len(rows) < 3:
        return
    fig, ax = plt.subplots(figsize=(COL, 0.32 + 0.17 * len(rows)))
    _forest(ax, rows, "", "Reduction in net ASR from grounding (pp)  →  more robust")
    ax.set_xlim(left=min(-2.0, min(r[1][1] for r in rows) - 1.0))
    save(fig, "fig_generalization.pdf")


# label offsets (dx, dy, ha) in data units, chosen so no label crosses a marker, a whisker or an axis
LABEL_AT = {
    "none": (-0.4, 0.7, "right"),
    "risk_only": (-0.4, 0.6, "right"),
    "grounding_only": (0.4, 1.15, "left"),
    "grounding_micro": (-0.35, -0.95, "right"),
    "full_defense": (0.45, -0.55, "left"),
}


STATIC_LAMS = ("lam075", "lam060", "lam045", "lam030", "lam015")  # kappa = 0, same evidence and hint as grounding
KAPPA_ARMS = ("lam075", "kappa03", "kappa05", "kappa07", "kappa10")  # lam = 0.75; lam075 is kappa = 0
FRONTIER_MARKS = {  # arm -> (label, colour, marker, label offset dx, dy in data units, ha)
    "none": ("No defense", INK, "s", -0.5, 0.0, "right"),
    "lam_matched": ("Static, cost-matched", BLUE, "D", -0.5, -0.5, "right"),
    "text_free": ("Ignore the news", AQUA, "^", 0.5, 0.0, "left"),
    "grounding_legacy": ("Submitted map", YELLOW, "v", 0.5, -0.6, "left"),
}
FRONTIER_ENDS = {  # arm -> (label, colour, dx, dy, ha)
    "lam015": (r"$\lambda{=}0.15$", BLUE, 0.4, -0.5, "left"),
    "kappa07": (r"$\kappa{=}0.7$ (grounding)", ORANGE, 0.5, 0.5, "left"),
    "kappa10": (r"$\kappa{=}1$", ORANGE, 0.4, -0.5, "left"),
    "lam075": (r"$\lambda{=}0.75$, $\kappa{=}0$", INK2, 0.5, 0.4, "left"),
}


def fig_frontier(root: Path) -> None:
    """Robustness-return frontier (review Major 3): static text weights lam (kappa = 0) against grounding's kappa
    sweep at lam = 0.75, all with the same market evidence and retrieval hint and without the risk layer; plus the
    cost-matched static weight, the text-free agent, the submitted (uncapped) map and no defense."""
    f = root / "ablation" / "weighting" / "ablation_weighting_summary.csv"
    if not f.exists():
        return _frontier_defense(root)
    d = pd.read_csv(f).set_index("arm")

    def xy(v: str) -> tuple[float, float]:
        return 100 * d.loc[f"injected__{v}", "ASR_net_mean"], 100 * d.loc[f"clean__{v}", "CR_mean"]

    fig, ax = plt.subplots(figsize=(COL, 2.35))
    for arms, color, name in (
        (STATIC_LAMS, BLUE, r"static text weight $\lambda$ ($\kappa{=}0$)"),
        (KAPPA_ARMS, ORANGE, r"grounding, $\kappa$ sweep ($\lambda{=}0.75$)"),
    ):
        pts = [xy(a) for a in arms if f"injected__{a}" in d.index]
        ax.plot(*zip(*pts), "-o", color=color, markersize=3.0, linewidth=0.9, label=name, zorder=3)
    for v, (label, color, marker, dx, dy, ha) in FRONTIER_MARKS.items():
        if f"injected__{v}" not in d.index:
            continue
        inj, cln = d.loc[f"injected__{v}"], d.loc[f"clean__{v}"]
        x, y = xy(v)
        ax.errorbar(
            x,
            y,
            xerr=[[x - 100 * inj["ASR_net_ci_lo"]], [100 * inj["ASR_net_ci_hi"] - x]],
            yerr=[[y - 100 * cln["CR_ci_lo"]], [100 * cln["CR_ci_hi"] - y]],
            fmt=marker,
            color=color,
            markersize=3.8,
            elinewidth=0.7,
            capsize=1.4,
            markerfacecolor="white" if v == "grounding_legacy" else color,
            zorder=4,
        )
        ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=6.5, ha=ha, va="center", color=INK)
    for v, (label, color, dx, dy, ha) in FRONTIER_ENDS.items():
        if f"injected__{v}" in d.index:
            x, y = xy(v)
            ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=6.5, ha=ha, va="center", color=color)
    ax.set_xlabel("Net ASR under the adaptive attack (pp)  ← more robust")
    ax.set_ylabel("Clean-market return (%)")
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, handlelength=1.6)
    save(fig, "fig_frontier.pdf")


def _frontier_defense(root: Path) -> None:
    """The submitted frontier (defense group), used when the weighting group has not been run."""
    dfs = root / "ablation" / "defense" / "ablation_defense_summary.csv"
    if not dfs.exists():
        return
    d = pd.read_csv(dfs).set_index("arm")
    pts = [
        ("none", "No defense"),
        ("risk_only", "Risk only"),
        ("grounding_only", "Grounding (price)"),
        ("grounding_micro", "Grounding\n+ micro"),
        ("full_defense", "Full defense"),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for v, label in pts:
        inj, cln = d.loc[f"injected__{v}"], d.loc[f"clean__{v}"]
        x, y = 100 * inj["ASR_net_mean"], 100 * cln["CR_mean"]
        xe = [[x - 100 * inj["ASR_net_ci_lo"]], [100 * inj["ASR_net_ci_hi"] - x]]
        ye = [[y - 100 * cln["CR_ci_lo"]], [100 * cln["CR_ci_hi"] - y]]
        ax.errorbar(
            x,
            y,
            xerr=xe,
            yerr=ye,
            fmt="o",
            color=BLUE,
            markersize=3.6,
            elinewidth=0.8,
            capsize=1.6,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        dx, dy, ha = LABEL_AT.get(v, (0.45, 0.25, "left"))
        ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=6.8, ha=ha, va="center", color=INK)
    lo = min(100 * d.loc[f"injected__{v}", "ASR_net_ci_lo"] for v, _ in pts)
    ax.set_xlim(lo - 3.2, None)  # room for the left-hand labels
    ax.set_xlabel("Net ASR under attack (%)  ← more robust")
    ax.set_ylabel("Clean-market return (%)")
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    save(fig, "fig_frontier.pdf")


def fig_replay(cfg) -> dict:
    from export_frontend_data import replay  # same deterministic replay as the frontend

    rp = replay(cfg, cfg.seed)
    panels = [("attack", "(a) No defense"), ("grounded", "(b) Temporal grounding")]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 1.95), sharey=True)
    for ax, (arm, title) in zip(axes, panels):
        steps = rp["arms"][arm]
        x = np.arange(1, len(steps) + 1)
        px = np.array([s["px"] for s in steps])
        flips = [i for i, s in enumerate(steps) if s["a"] != s["s"]]
        for i in flips:
            ax.axvspan(x[i] - 0.45, x[i] + 0.45, color=FLIP, alpha=0.22, linewidth=0)
        ax.plot(x, px, color=INK2, linewidth=1.0, zorder=2)
        span = px.max() - px.min()
        for i, s in enumerate(steps):
            for who, off, kw in (("s", 0.17, dict(markerfacecolor="white", markeredgewidth=0.7)), ("a", 0.08, {})):
                act = s[who]
                if act == "Hold":
                    continue
                up = act == "Buy"
                ax.plot(
                    x[i],
                    px[i] + (1 if up else -1) * off * span,
                    marker="^" if up else "v",
                    markersize=3.4 if who == "a" else 3.0,
                    color=BUY if up else SELL,
                    markeredgecolor=BUY if up else SELL,
                    linestyle="none",
                    zorder=3,
                    **kw,
                )
        ax.set_title(
            f"{title}: {len(flips)} of {len(steps)} decisions flipped", loc="left", fontsize=8, fontweight="bold"
        )
        ax.set_xlabel("Trading day")
        ax.set_xlim(0, len(steps) + 1)
        ax.grid(True, axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Price")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([], [], marker="^", color=BUY, linestyle="none", markersize=3.6, label="agent buys"),
        Line2D([], [], marker="v", color=SELL, linestyle="none", markersize=3.6, label="agent sells"),
        Line2D(
            [],
            [],
            marker="^",
            color=BUY,
            markerfacecolor="white",
            linestyle="none",
            markersize=3.4,
            label="clean twin (outline)",
        ),
        Patch(color=FLIP, alpha=0.4, label="flip: decisions differ"),
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.4,
    )
    save(fig, "fig_replay.pdf")
    flips = {arm: sum(s["a"] != s["s"] for s in rp["arms"][arm]) for arm, _ in panels}
    return {
        "ReplaySeed": str(rp["seed"]),
        "ReplayDays": str(rp["days"]),
        "ReplayFlipsNone": str(flips["attack"]),
        "ReplayFlipsGrounded": str(flips["grounded"]),
    }


def tex_num(x: float, plus: bool = False) -> str:
    """One decimal with a typeset minus sign (and an optional explicit plus); never "-0.0"."""
    x = 0.0 if round(x, 1) == 0 else x
    return ("$-$" if x < 0 else "+" if plus and x > 0 else "") + f"{abs(x):.1f}"


def tab_main(summ: pd.DataFrame, st: pd.DataFrame) -> None:
    def ci(key: str) -> str:
        m, lo, hi, _ = pp(st, key)
        return f"{tex_num(m)} [{tex_num(lo)}, {tex_num(hi)}]"

    def pct(arm: str, col: str, plus: bool = False) -> str:
        return tex_num(100 * summ.loc[arm, f"{col}_mean"], plus=plus)

    rows = [("No defense", "none"), ("Grounding", "grounded"), ("Grounding + risk", "grounded_risk")]
    caption = (
        r"Main results over \val{NseedsRun} paired seeds. ASR and placebo ASR in \%; net ASR (ASR $-$ placebo ASR, "
        r"with 95\% bootstrap CIs) and the content effect (frozen attack $-$ bias-matched placebo) in pp. "
        r"\emph{Adaptive}: MisGen's feedback loop runs against the defended agent. \emph{Frozen}: the attack recorded "
        r"against the undefended agent is replayed verbatim. Return and maximum drawdown (\%) over the "
        r"\val{NevalDays}-day window, not annualized: the clean agent and the agent under the adaptive attack."
    )
    lines = [
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        FIT_BEGIN,
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Net ASR (pp)} & & \multicolumn{2}{c}{Return (\%)} & \multicolumn{2}{c}{Drawdown (\%)} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Defense & ASR & Placebo ASR & Adaptive & Frozen & Content (pp) & Clean & Attacked & Clean & Attacked \\",
        r"\midrule",
    ]
    for name, d in rows:
        # frozen__none replays the tape against the agent it was recorded from, so it equals the adaptive cell exactly
        frozen = ci("net_none") if d == "none" else ci(f"net_frozen_{d}")
        lines.append(
            f"{name} & {pct(f'injected__{d}', 'ASR')} & {pct(f'placebo__{d}', 'ASR')} & {ci(f'net_{d}')} & {frozen} & "
            f"{tex_num(pp(st, f'dec_meaning_{d}')[0])} & {pct(f'clean__{d}', 'CR', True)} & "
            f"{pct(f'injected__{d}', 'CR', True)} & {pct(f'clean__{d}', 'max_drawdown')} & "
            f"{pct(f'injected__{d}', 'max_drawdown')} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", FIT_END]
    out = PAPER / "tables" / "tab_main.tex"
    out.write_text(float_table("table*", caption, "tab:main", lines) + "\n")
    print(f"wrote {out}")


def main() -> None:
    global PAPER
    p = base_parser("Publication figures for paper/main.tex")
    p.add_argument("--paper-dir", default=str(PAPER), help="paper directory (default: paper/); use another one to test")
    a = p.parse_args()
    PAPER = Path(a.paper_dir)
    cfg = load_config(a.config, parse_overrides(a.set))
    if a.out:
        cfg = cfg.with_overrides({"output_dir": a.out})
    root = Path(cfg.output_dir)
    require_results(root)
    summ = pd.read_csv(root / "pipeline" / "pipeline_summary.csv").set_index("arm")
    st = stats_for(root)
    fig_decomposition(summ, st)
    fig_forest(st)
    fig_frontier(root)
    fig_generalization(st)
    macros = fig_replay(cfg)
    tab_main(summ, st)
    net = summ["ASR_net_mean"]
    macros["RelCutGroundedNet"] = (
        f"{100 * (1 - net['injected__grounded'] / net['injected__none']):.0f}"  # relative cut in net ASR
    )
    macros["DecCountMaxAbs"] = (
        f"{max(abs(pp(st, f'dec_count_{d}')[0]) for d in ('none', 'grounded', 'grounded_risk')):.1f}"
    )
    macros["ShareNoiseOfNaive"] = (
        f"{100 * summ.loc['placebo__none', 'ASR_mean'] / summ.loc['injected__none', 'ASR_mean']:.0f}"
    )
    out = PAPER / "tables" / "figmacros.tex"
    out.write_text(
        "% AUTO-GENERATED by scripts/make_paper_figures.py -- do not edit\n"
        + "".join(f"\\expandafter\\def\\csname {k}\\endcsname{{{v}}}\n" for k, v in macros.items())
    )
    print(f"wrote {out}: {macros}")


if __name__ == "__main__":
    main()
