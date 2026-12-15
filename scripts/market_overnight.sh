#!/usr/bin/env bash
# Long endogenous-market runs. Every stage resumes per seed; run it again after an interruption.
#   scripts/market_overnight.sh grid [workers]   # main grid, 100 seeds
#   scripts/market_overnight.sh lag  [workers]   # grounded agents read five-day-old evidence, 100 seeds
#   scripts/market_overnight.sh llm              # local Ollama reader, 30 seeds, one process
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
PY=${PY:-../.venv/bin/python}
W=${2:-6}
case "${1:?stage: grid | lag | llm}" in
grid)
  O=outputs/market_grid
  $PY scripts/run_market.py --seeds 100 --shares 0 0.25 0.5 0.75 1 --impacts 0.01 0.02 0.05 0.1 --workers "$W" --out $O ;;
lag)
  O=outputs/market_grid_lag5
  $PY scripts/run_market.py --seeds 100 --shares 0.5 1 --impacts 0.02 0.05 --set market.evidence_lag=5 --workers "$W" --out $O ;;
llm)
  O=outputs/market_llm
  make -C .. llm-up
  $PY scripts/run_market.py --seeds 30 --shares 0 0.5 1 --impacts 0.02 0.05 --attacks placebo standard conflict prime --no-gain \
    --set agent.text_scorer=llm --set llm.provider=ollama --set llm.model=qwen2.5:7b --workers 1 --out $O
  make -C .. llm-down ;;
esac
$PY scripts/market_report.py "$O" > /dev/null
echo "finished: $O/report.md"
