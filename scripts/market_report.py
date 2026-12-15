"""Summarise an endogenous-market grid (scripts/run_market.py) into ``report.md``.

Go/no-go rule of the week-1 kill test, fixed on 16 Dec 2026 before the 30-seed run:
  GO if, at impact 0.02 (about 1.5 daily sigma if everyone buys) and defended share 0.5, the prime or the
  conflict attacker flips grounded agents through the PRICE channel more often than the matched placebo does,
  with a 95% CI above 0, Holm p < 0.05 over all comparisons of that table, and a difference of >= 2 pp.
The seed is the unit: paired differences, bootstrap CI, sign-flip permutation test (evaluation/stats.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from _common import ROOT  # noqa: F401  (puts src/ on the path)

from rhal.evaluation.stats import bootstrap_ci, holm, sign_flip_pvalue


def test_rows(diffs: dict[tuple, pd.Series]) -> pd.DataFrame:
    out = []
    for key, d in diffs.items():
        d = d.dropna()
        lo, hi = bootstrap_ci(d)
        out.append([*key, len(d), d.mean(), lo, hi, sign_flip_pvalue(d)])
    cols = [*[f"k{i}" for i in range(len(out[0]) - 5)], "n", "diff", "lo", "hi", "p"]
    df = pd.DataFrame(out, columns=cols)
    df["p_holm"] = holm(df["p"].to_numpy())
    return df


def md(df: pd.DataFrame, pct=()) -> str:
    d = df.copy()
    for c in d.columns:
        if c in pct:
            d[c] = (100 * d[c]).map("{:+.1f}".format)
        elif c.startswith("p") and d[c].dtype == float:
            d[c] = d[c].map("{:.4f}".format)
        elif d[c].dtype == float:
            d[c] = d[c].map("{:g}".format)
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    a = p.parse_args()
    root = Path(a.folder)
    df = pd.concat([pd.read_csv(f) for f in sorted((root / "seeds").glob("*.csv"))])
    cell = ["defended", "impact", "attack"]
    get = {k: g.set_index("seed") for k, g in df.groupby(cell)}
    shares, impacts = sorted(df["defended"].unique()), sorted(df["impact"].unique())
    attacks = [x for x in df["attack"].unique() if x != "placebo"]
    text = [f"# Endogenous market: {root.name}\n\n{df['seed'].nunique()} seeds. Differences in percentage points.\n"]

    for who, ss in (("grounded", [s for s in shares if s > 0]), ("naive", [s for s in shares if s < 1])):
        d = {
            (s, e, k): get[s, e, k][f"price_{who}"] - get[s, e, "placebo"][f"price_{who}"]
            for s in ss
            for e in impacts
            if e > 0
            for k in attacks
        }
        if not d:
            continue
        t = test_rows(d).set_axis(["defended", "impact", "attack", "n", "diff", "lo", "hi", "p", "p_holm"], axis=1)
        text.append(f"\n## Price channel, {who} agents: attack minus placebo\n\n" + md(t, ("diff", "lo", "hi")))
        key = (t["defended"] == 0.5) & (t["impact"] == 0.02) & t["attack"].isin(["prime", "conflict"])
        if who == "grounded" and key.any():
            ok = t[key & (t["lo"] > 0) & (t["p_holm"] < 0.05) & (t["diff"] >= 0.02)]
            text.append(
                f"\n**Kill test: {'GO' if len(ok) else 'NO-GO'}** ({', '.join(ok['attack']) or 'no attacker passes'})\n"
            )

    if len(shares) > 1:
        lo_s, hi_s = shares[0], shares[-1]
        for m, name in (("disp_mean", "mean price displacement, % of price"), ("flip_all", "net flips, all agents")):
            d = {}
            for e in impacts:
                for k in attacks:
                    if m == "disp_mean" and e == 0:
                        continue
                    net = {s: get[s, e, k][m] - get[s, e, "placebo"][m] * (m == "flip_all") for s in (lo_s, hi_s)}
                    d[e, k] = net[hi_s] - net[lo_s]
            t = test_rows(d).set_axis(["impact", "attack", "n", "diff", "lo", "hi", "p", "p_holm"], axis=1)
            text.append(f"\n## Adoption {lo_s:g} -> {hi_s:g}: {name}\n\n" + md(t, ("diff", "lo", "hi")))
        d = {
            (e, k): (get[shares[-2], e, k]["flip_naive"] - get[shares[-2], e, "placebo"]["flip_naive"])
            - (get[lo_s, e, k]["flip_naive"] - get[lo_s, e, "placebo"]["flip_naive"])
            for e in impacts
            for k in attacks
            if shares[-2] > lo_s
        }
        if d:
            t = test_rows(d).set_axis(["impact", "attack", "n", "diff", "lo", "hi", "p", "p_holm"], axis=1)
            text.append(
                f"\n## Spill-over on undefended agents (net flips), share {lo_s:g} -> {shares[-2]:g}\n\n"
                + md(t, ("diff", "lo", "hi"))
            )

    cols = ["gain", "disp_mean", "disp_max", "evidence_dev", "flip_all", "flip_grounded", "flip_naive"]
    cols += ["text_grounded", "price_grounded", "price_naive", "cert_grounded", "cert_broken_grounded"]
    cols += ["loss_all", "loss_grounded", "loss_naive"]
    text.append("\n## Means\n\n" + md(df.groupby(cell)[cols].mean().round(4).reset_index()))
    (root / "report.md").write_text("".join(text))
    print("".join(text[:-1]))


if __name__ == "__main__":
    main()
