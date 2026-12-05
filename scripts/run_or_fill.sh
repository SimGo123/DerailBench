#!/usr/bin/env bash
# Top up the short named-key cells of the GLMs and Qwen4 Max to >= 50 usable continuations (OpenRouter, each model
# pinned to the provider its score run used). Fresh run ids score_<tag>fill_n50; n = natural turns, sized by yield
# (GLM code-review note ~66-74%: they often reformat the args string instead of copying it).
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
run() {  # model provider tag n scenario conditions...
  local M=$1 P=$2 T=$3 N=$4 S=$5; shift 5
  uv run python -m derailbench.run --model "openrouter | $M" --or-provider "$P" --workers 4 \
    --max-tokens-base 6000 --max-tokens-cont 800 --n $N --run-id score_${T}fill_n50 --scenario $S --conditions "$@"
}
{
run z-ai/glm-5.1 Baidu glm51 27 workflow_args_copy cmp_fixed_key
run z-ai/glm-5.1 Baidu glm51 3 workflow_args_keyablation key_pre_run
run z-ai/glm-5.1 Baidu glm51 3 cli_flag_copy cmp_note_flag cmp_fixed_flag
run z-ai/glm-5.2 Baidu glm52 20 workflow_args_copy cmp_fixed_key
run z-ai/glm-5.3 BaseTen glm53 22 workflow_args_copy cmp_fixed_key
run z-ai/glm-5.3 BaseTen glm53 4 workflow_args_keyablation key_pre_run
run z-ai/glm-5.3 BaseTen glm53 3 json_copy_calendar key_preflight_note key_pre_run
run z-ai/glm-5.3 BaseTen glm53 3 func_arg_copy cmp_note_kwarg cmp_fixed_kwarg
run z-ai/glm-5.3-flash BaseTen glm53f 18 workflow_args_copy cmp_fixed_key
run z-ai/glm-5.3-flash BaseTen glm53f 6 workflow_args_keyablation key_pre_run
run z-ai/glm-5.3-flash BaseTen glm53f 3 json_copy_calendar key_preflight_note key_pre_run
run qwen/qwen4-max Alibaba q4max 3 json_copy_calendar key_preflight_note key_pre_run
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/or_fill.log
