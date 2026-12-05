#!/usr/bin/env bash
# DeepSeek V4 Pro 0813: continuations on BaseTen (thinking resent as <think> in the content) from the natural turns
# generated on CoreWeave (score_dsv4pro_n50). CoreWeave's own continuations are invalid: with nothing inserted
# (`clean`) it does not resume the cut cleanly (`">`, sub-word fragments), BaseTen does (dsv4pro_cutcheck_*, 2026-12-03).
#   bash scripts/run_dsv4pro_bt.sh        (needs OPENROUTER_API_KEY in the env)
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
SRC=score_dsv4pro_n50; R=score_dsv4probt_n50
C=(--model "openrouter | deepseek/deepseek-v4-pro-0813" --or-provider BaseTen --think-in-content
   --workers 4 --max-tokens-base 6000 --max-tokens-cont 800 --n 50 --from-run $SRC)
{
# code-review natural turns sit in *_anchorfail (their first cut failed on V4 Pro's triple escaping, fixed since)
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario workflow_args_copy \
  --from-scenario workflow_args_copy_anchorfail --conditions cmp_fixed_key
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario workflow_args_keyablation \
  --from-scenario workflow_args_keyablation_anchorfail --conditions key_pre_run
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario json_copy_calendar \
  --conditions key_preflight_note key_pre_run extra_json_field
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario cli_flag_copy --conditions cmp_note_flag cmp_fixed_flag
uv run python -m derailbench.run "${C[@]}" --run-id $R --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
# calendar comma: 50 turns above + 19 passes = 1000
for i in $(seq -w 1 19); do
  uv run python -m derailbench.run "${C[@]}" --run-id dsv4probt_comma_p$i --scenario json_copy_calendar \
    --conditions extra_json_field
done
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/or_dsv4probt.log
