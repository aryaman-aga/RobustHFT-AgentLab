#!/usr/bin/env python
"""Re-run every word-list (lexicon) experiment and rebuild the paper, in one command.

    .venv/bin/python scripts/rerun_all.py            # everything, on default_workers() cores
    .venv/bin/python scripts/rerun_all.py --workers 4
    .venv/bin/python scripts/rerun_all.py --from 4   # resume at step 4 after a stop or a crash

Steps (each shows a progress bar; the details of every step go to outputs/logs/rerun_all.log):
  1. tests            the test suite must pass before hours of computing
  2. backup           copies the current results to outputs/_backup_<time>/ (nothing is deleted)
  3. calibration      cost-matched static text weight on 50 held-out seeds, both worlds; stops if it
                      differs from lam_matched / lam_matched_timing in configs/ablation.yaml
  4. pipeline         main experiment, 100 simulated markets
  5. ablations        every ablation group except timing, 100 markets
  6. price impact     fake news that also moves prices, 100 markets
  7. news timing      pipeline + timing group with news partly priced in (data.rho_same_day = 0.5)
  8. real prices      BTC-USD, 67 windows (skipped if data/real/btc_usd.csv is missing)
  9. report           paper tables, numbers and figures (make_report_tables, make_paper_figures)
 10. showcase data    frontend/data.js for the animated showcase
 11. paper PDFs       IEEE (tectonic) and AAAI (pdfLaTeX from .venv/tinytex), when the tools exist

Not re-run: the local-LLM reader replication (outputs/llm/), which does not use the word-list
reader, and the trained detector (outputs/models/detector.pkl), which does not use it either.
On an 8-core laptop with 6 workers expect about 3.5-4.5 hours; close heavy apps while it runs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from _common import ROOT
from _parallel import default_workers

PY = sys.executable
OUT = ROOT / "outputs"
LOG = OUT / "logs" / "rerun_all.log"
RESULT_DIRS = ("pipeline", "ablation", "price_impact", "news_timing", "real_btc", "calibration")
TIMING = ["--set", "data.rho_same_day=0.5"]  # the news-timing world (step 7, calibration --tag timing)


def run(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> None:
    """Run a command: its progress bars (stderr) show in the terminal, its log lines (stdout) go to LOG."""
    with open(LOG, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        r = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=None, env=env)
    if r.returncode != 0:
        tail = LOG.read_text().splitlines()[-25:]
        raise SystemExit(f"\nStep failed ({' '.join(cmd[:2])}). Last log lines:\n" + "\n".join(tail))


def step_tests(w: int) -> None:
    run([PY, "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider", "-x"])


def step_backup(w: int) -> None:
    dest = OUT / f"_backup_{datetime.now():%Y%m%d_%H%M%S}"
    for d in RESULT_DIRS:
        if (OUT / d).exists():
            shutil.copytree(OUT / d, dest / d)
    if (OUT / "report.md").exists():
        shutil.copy2(OUT / "report.md", dest / "report.md")
    print(f"    old results copied to {dest.relative_to(ROOT)}")


def step_calibration(w: int) -> None:
    """Re-derive the cost-matched static weights and stop if configs/ablation.yaml holds other values."""
    import json

    from rhal.utils.io import load_yaml

    abl = load_yaml(ROOT / "configs" / "ablation.yaml")["ablations"]
    expect = {
        "default": abl["weighting"]["lam_matched"]["agent.text_weight"],
        "timing": abl["timing"]["lam_matched_timing"]["agent.text_weight"],
    }
    for tag, extra in (("default", []), ("timing", TIMING)):
        run([PY, "scripts/calibrate_static_weight.py", "--seeds", "50", "--tag", tag, "--workers", str(w)] + extra)
        got = json.loads((OUT / "calibration" / f"static_weight_{tag}.json").read_text())["chosen"]
        if abs(got - expect[tag]) > 1e-9:
            raise SystemExit(
                f"\nThe cost-matched static weight ({tag} world) is now {got}, but configs/ablation.yaml says "
                f"{expect[tag]}. Update it there (and in the paper's text if quoted), then resume with --from 4."
            )
        print(f"    {tag} world: lam_matched = {got} (matches configs/ablation.yaml)")


def step_pipeline(w: int) -> None:
    run([PY, "scripts/run_pipeline.py", "--workers", str(w)])


def step_ablations(w: int) -> None:
    run([PY, "scripts/run_ablation.py", "--workers", str(w)])


def step_price_impact(w: int) -> None:
    run([PY, "scripts/run_price_impact.py", "--workers", str(w)])


def step_news_timing(w: int) -> None:
    out = ["--out", "outputs/news_timing", "--workers", str(w)] + TIMING
    run([PY, "scripts/run_pipeline.py"] + out)
    run([PY, "scripts/run_ablation.py", "--group", "timing"] + out)


def step_real_prices(w: int) -> None:
    if not (ROOT / "data" / "real" / "btc_usd.csv").exists():
        print("    skipped: data/real/btc_usd.csv is missing (run `make real-data` once, then --from 8)")
        return
    run(
        [PY, "scripts/run_pipeline.py", "--seeds", "67", "--out", "outputs/real_btc", "--workers", str(w)]
        + ["--set", "data.source=real", "--set", "grounding.analog_scale=auto"]
    )


def step_report(w: int) -> None:
    run([PY, "scripts/make_report_tables.py"])
    run([PY, "scripts/make_paper_figures.py"])


def step_showcase(w: int) -> None:
    run([PY, "scripts/export_frontend_data.py"])


def step_papers(w: int) -> None:
    if shutil.which("tectonic"):
        run(["tectonic", "main.tex"], cwd=ROOT / "paper")
        print("    paper/main.pdf (IEEE, with author names)")
    else:
        print("    skipped the IEEE PDF: tectonic is not installed")
    texbins = sorted((ROOT / ".venv" / "tinytex" / "TinyTeX" / "bin").glob("*"))
    if texbins:
        env = {**os.environ, "PATH": f"{texbins[0]}:{os.environ['PATH']}"}
        aaai = ROOT / "paper" / "aaai"
        for cmd in (["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"]) + (
            ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ) * 2:
            run(cmd, cwd=aaai, env=env)
        print("    paper/aaai/main.pdf (AAAI-27, anonymous)")
    else:
        print("    skipped the AAAI PDF: pdfLaTeX is not installed in .venv/tinytex")


STEPS = [
    ("tests", step_tests, "1 min"),
    ("backup of the current results", step_backup, "seconds"),
    ("cost-matched static weight (calibration)", step_calibration, "~3 min"),
    ("main experiment (pipeline)", step_pipeline, "~10 min"),
    ("ablations", step_ablations, "~2.5-3.5 hours"),
    ("price impact", step_price_impact, "~20 min"),
    ("news timing", step_news_timing, "~15 min"),
    ("real BTC-USD prices", step_real_prices, "~5 min"),
    ("paper tables and figures", step_report, "1 min"),
    ("showcase data", step_showcase, "1 min"),
    ("paper PDFs", step_papers, "1 min"),
]


def use_project_venv() -> None:
    """Restart under this repo's .venv if another Python (e.g. another clone's venv) started us.

    Another clone's venv imports *its own* rhal, so the runs would silently use old code."""
    venv_py = ROOT / ".venv" / "bin" / "python"
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve() and venv_py.exists():
        print(f"Switching to this project's Python: {venv_py.relative_to(ROOT)}", flush=True)
        os.chdir(ROOT)
        os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])
    import rhal

    if not Path(rhal.__file__).resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit(f"rhal is imported from {rhal.__file__}, not from {ROOT}. Run `make install` here first.")


def main() -> None:
    use_project_venv()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--workers", type=int, default=default_workers(), help="CPU processes (default: %(default)s)")
    p.add_argument("--from", dest="start", type=int, default=1, help="resume at this step number")
    a = p.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    os.environ["RHAL_QUIET"] = "1"  # child scripts log warnings only; progress bars stay readable
    print(f"Re-running the experiments on {a.workers} CPU processes. Details: {LOG.relative_to(ROOT)}")
    t_all = time.time()
    for k, (name, fn, eta) in enumerate(STEPS, 1):
        if k < a.start:
            continue
        print(f"\n[{k}/{len(STEPS)}] {name} (expected {eta}) ...", flush=True)
        t0 = time.time()
        fn(a.workers)
        print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(
        f"\nAll done in {(time.time() - t_all) / 60:.0f} min. Tell Claude it finished: the paper text gets re-checked"
    )
    print("against the new numbers before anything is uploaded or committed.")


if __name__ == "__main__":
    main()
