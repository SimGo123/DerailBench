#!/usr/bin/env bash
# Kimi K2.6 via OpenRouter pinned to the Moonshot provider (partial-mode prefill; smoke 2026-12-01: prefill + thinking
# resend honoured). The 8 named-key cells on 50 fresh natural turns each, then the calendar comma condition:
# the 50 calendar natural turns + 19 passes on them = 1000 continuations.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
C=(--model "openrouter | moonshotai/kimi-k2.6" --or-provider "Moonshot AI" --n 50 --workers 4
   --max-tokens-base 6000 --max-tokens-cont 800)
R=score_k26or_n50
{
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario workflow_args_copy --conditions cmp_fixed_key
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario workflow_args_keyablation --conditions key_pre_run
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario json_copy_calendar \
  --conditions key_preflight_note key_pre_run extra_json_field
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario cli_flag_copy --conditions cmp_note_flag cmp_fixed_flag
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
for i in $(seq -w 1 19); do
  uv run python -m derailbench.run "${C[@]}" --run-id k26or_comma_p$i --scenario json_copy_calendar --from-run $R \
    --conditions extra_json_field
done
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/k26or.log
