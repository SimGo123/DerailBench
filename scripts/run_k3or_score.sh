#!/usr/bin/env bash
# Kimi K3 via OpenRouter, pinned to the Moonshot provider (only it honours partial-mode prefill):
# the missing named-key cells (CLI note, kwarg note + action) on fresh natural turns, then the calendar comma
# condition: 50 fresh calendar natural turns + 19 passes on them = 1000 continuations.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
C=(--model "openrouter | moonshotai/kimi-k3" --or-provider "Moonshot AI" --n 50 --workers 4
   --max-tokens-base 6000 --max-tokens-cont 800)
R=score_k3or_n50
{
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario cli_flag_copy --conditions cmp_note_flag
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario json_copy_calendar --conditions extra_json_field
for i in $(seq -w 1 19); do
  uv run python -m derailbench.run "${C[@]}" --run-id k3or_comma_p$i --scenario json_copy_calendar --from-run $R \
    --conditions extra_json_field
done
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/k3or.log
