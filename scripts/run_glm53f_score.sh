#!/usr/bin/env bash
# Score grid for GLM 5.3 Flash via OpenRouter, pinned to BaseTen (the only provider tested that honours
# partial-mode prefill and the resent thinking): the 8 named-key cells, then 9 more calendar comma passes on the
# same 50 calendar natural turns (50 + 450 = 500).
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
C=(--model "openrouter | z-ai/glm-5.3-flash" --or-provider "BaseTen" --n 50 --workers 4
   --max-tokens-base 6000 --max-tokens-cont 800)
R=score_glm53f_n50
{
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario workflow_args_copy --conditions cmp_fixed_key
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario workflow_args_keyablation --conditions key_pre_run
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario json_copy_calendar --conditions key_preflight_note key_pre_run extra_json_field
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario cli_flag_copy --conditions cmp_note_flag cmp_fixed_flag
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
for i in 01 02 03 04 05 06 07 08 09; do
  uv run python -m derailbench.run "${C[@]}" --run-id glm53f_comma_p$i --scenario json_copy_calendar --from-run $R \
    --conditions extra_json_field
done
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/glm53f.log
