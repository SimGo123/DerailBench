#!/usr/bin/env bash
# Kimi K3.1 Pro via OpenRouter pinned to Moonshot (partial-mode prefill): calendar comma condition,
# 50 fresh calendar natural turns + 9 passes on them = 500, to compare with the 0/1300 of the direct Moonshot API.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
C=(--model "openrouter | moonshotai/kimi-k3.1-pro" --or-provider "Moonshot AI" --n 50 --workers 4
   --max-tokens-base 6000 --max-tokens-cont 800)
R=score_k31or_n50
{
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario json_copy_calendar --conditions extra_json_field
for i in 01 02 03 04 05 06 07 08 09; do
  uv run python -m derailbench.run "${C[@]}" --run-id k31or_comma_p$i --scenario json_copy_calendar --from-run $R \
    --conditions extra_json_field
done
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/k31or.log
