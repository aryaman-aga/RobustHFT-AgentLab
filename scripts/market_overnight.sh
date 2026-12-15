#!/usr/bin/env bash
# Overnight chain for the endogenous market. Every stage resumes per seed; run it again after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PY=../.venv/bin/python
G=outputs/market_grid L=outputs/market_llm
$PY scripts/run_market.py --seeds 100 --shares 0 0.25 0.5 0.75 1 --impacts 0.01 0.02 0.05 0.1 --workers 6 --out $G
$PY scripts/market_report.py $G > /dev/null
# laundering-resistant evidence, first candidate: the same market read five days late
$PY scripts/run_market.py --seeds 100 --shares 0.5 1 --impacts 0.02 0.05 --set market.evidence_lag=5 --workers 6 --out ${G}_lag5
$PY scripts/market_report.py ${G}_lag5 > /dev/null
# local LLM reader (one process: a 7B model takes about 5 GB)
curl -fs -m 5 http://127.0.0.1:11434/api/tags > /dev/null || make -C .. llm-up
$PY scripts/run_market.py --seeds 30 --shares 0 0.5 1 --impacts 0.02 0.05 --attacks placebo standard conflict prime --no-gain \
  --set agent.text_scorer=llm --set llm.provider=ollama --set llm.model=qwen2.5:7b --workers 1 --out $L
$PY scripts/market_report.py $L > /dev/null
make -C .. llm-down
echo "overnight chain finished"
