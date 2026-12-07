# Status and roadmap

Last updated 8 Dec 2026. The paper was submitted to the AAAI-27 FinFM workshop (OpenReview, non-archival) on 10 Nov 2026. A revision for an archival venue is in progress on the `paper-v2-revision` branch.

## Done

**Framework**
- Synthetic market with template news.
- Trading agent: perception, profile, memory and action, with a lexicon surrogate policy.
- MisGen attacker: bias, minor-edit and rewrite operators, similarity and detector filters, Pólya urn.
- Paired twin simulation.

**Defense layer**
- Market evidence with leak-free historical analogs.
- Temporal grounding.
- Risk layer.

**Fair measurement**
- Placebo ladder.
- Frozen-attack replay.
- Common random numbers.
- One-step counterfactual ASR.
- Paired statistics: bootstrap CIs, sign-flip permutation tests, Holm correction per family.
- No-lookahead mutation tests for prices and for text.

**Results and paper**
- 100-seed results, re-run after the text-lookahead fix.
- IEEE paper (8 pages), merged to `main` in PR #3.
- Lexicon negation bug fixed (10 Nov 2026); every experiment re-run with `scripts/experiments/rerun_all.py` and the paper text re-checked against the new statistics.

**Reviewer round** (merged in PR #4)
- Local LLM through Ollama, installed inside `.venv`: reader mode (30 seeds) and decider mode (smoke-tested only), with loud failures.
- Real BTC-USD prices, one historical window per seed.
- Baselines: text-free agent, detection filter, robust aggregation.
- Defense-aware attackers: evidence-aligned and conflict-seeking.
- Shrink-on-conflict rule and position-gap metric.
- Price-impact stress test.
- Generalization figure and main-text baseline table.
- Paper sections on the baselines, the generalization tests (LLM reader, BTC-USD, aware attackers, price impact) and the shrink fix.
- Strict config validation, ruff formatting, refreshed docs.
- AAAI-27 submission build, Overleaf zip, OpenReview form text and anonymized code supplement.
- Live demo (`make demo`): type a genuine and a fake headline and watch the agent with and without the defense layer.
- README rewritten for a teammate on a new computer; `make install` checks for Python 3.12+.

**Submission and reports**
- AAAI-27 FinFM submission on OpenReview, 10 Nov 2026 (anonymous AAAI build compiled with pdfLaTeX).
- arXiv package of the named IEEE build (`paper/arxiv/`, git-ignored), built 1 Dec 2026; not posted yet.
- End-term BTP report (`reports/endterm/`).

## Now

- Revision on `paper-v2-revision`: capped grounding map, certificate, isolation knobs, money metrics, insider attacker and news-timing experiments, and a 30-seed rerun of the LLM reader.
- Post the arXiv preprint once all authors agree.

## Later, for an archival venue

- LLM decider at scale (10 seeds, about 20 h on the laptop; run overnight with nothing else running).
- Conflict-seeking attacker against no defense and grounding alone (two arms in `aware_attack`, about 2.5 h).
- Replicate with a frontier API model, cached for reproducibility.
- Real news with an LLM-based attacker. The rule-based operators need template fields, so real headlines need LLM edits.
- Adaptive (online) price impact, where the market reacts while the attacker adapts.
- More assets and longer evaluation windows.
