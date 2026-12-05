#!/usr/bin/env bash
# Top up the 8 named-key cells of Kimi K3 and K3.1 Pro to >= 50 usable continuations, via OpenRouter pinned to the
# Moonshot provider (partial-mode prefill). Fresh run ids; n = natural turns, sized by each cell's usable-turn yield
# (K3 CLI ~30%, kwarg ~40%; K3.1 Pro CLI ~88%, kwarg ~70%).
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
run() {  # model tag n scenario conditions...
  local M=$1 T=$2 N=$3 S=$4; shift 4
  uv run python -m derailbench.run --model "openrouter | $M" --or-provider "Moonshot AI" --workers 4 \
    --max-tokens-base 6000 --max-tokens-cont 800 --n $N --run-id score_${T}fill_n50 --scenario $S --conditions "$@"
}
{
# K3.1 Pro first (small)
run moonshotai/kimi-k3.1-pro k31or 4 workflow_args_copy cmp_fixed_key
run moonshotai/kimi-k3.1-pro k31or 4 workflow_args_keyablation key_pre_run
run moonshotai/kimi-k3.1-pro k31or 10 cli_flag_copy cmp_note_flag cmp_fixed_flag
run moonshotai/kimi-k3.1-pro k31or 25 func_arg_copy cmp_note_kwarg cmp_fixed_kwarg
# K3
run moonshotai/kimi-k3 k3or 12 workflow_args_copy cmp_fixed_key
run moonshotai/kimi-k3 k3or 12 workflow_args_keyablation key_pre_run
run moonshotai/kimi-k3 k3or 6 json_copy_calendar key_preflight_note key_pre_run
run moonshotai/kimi-k3 k3or 120 cli_flag_copy cmp_note_flag cmp_fixed_flag
run moonshotai/kimi-k3 k3or 80 func_arg_copy cmp_note_kwarg cmp_fixed_kwarg
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/kimi_or_fill.log
