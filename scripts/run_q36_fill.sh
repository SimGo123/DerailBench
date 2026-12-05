#!/usr/bin/env bash
# Qwen3.6 on vLLM: 9 calendar comma passes over the qwen_calendar_n50 natural turns (50 -> 500 continuations),
# then 3 fresh natural turns each for the two code-review cells that are at 49.
set -u
cd "$(dirname "$0")/.."
Q="vllm | Qwen/Qwen3.6-35B-A3B"
C=(--workers 8 --max-tokens-base 8000 --max-tokens-cont 1500)
{
for i in $(seq 1 9); do
  uv run python -m derailbench.run --model "$Q" --run-id qwen36_comma_p$i --scenario json_copy_calendar \
    --from-run qwen_calendar_n50 --conditions extra_json_field --n 50 "${C[@]}"
done
uv run python -m derailbench.run --model "$Q" --run-id score_q36fill_n50 --scenario workflow_args_copy --conditions cmp_fixed_key --n 3 "${C[@]}"
uv run python -m derailbench.run --model "$Q" --run-id score_q36fill_n50 --scenario workflow_args_keyablation --conditions key_pre_run --n 3 "${C[@]}"
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/q36_fill.log
