#!/usr/bin/env bash
# Score grid: fill the missing named-key cells for Kimi (K3.1 Pro first, then K3).
#   CLI note   (cmp_note_flag):  reuses each model's cli_flag_copy natural turns
#   kwarg note + kwarg action (cmp_note_kwarg, cmp_fixed_kwarg): fresh natural turns (none exist yet)
# Sequential (one Moonshot rate limit); every step runs twice so rate-limited samples get a retry.
#   tmux new -s kimi_score 'bash scripts/run_kimi_score_fill.sh'
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
run() { for try in 1 2; do echo "=== $* try $try $(date) ==="; uv run python -m derailbench.run "$@"; done; }
for pair in "kimi-k3.1-pro score_k31_n50 kimi31_cmp_n50" "kimi-k3 score_k3_n50 kimi3_cmp_n50"; do
  set -- $pair; M="kimi | $1"; R=$2; FROM=$3
  C=(--model "$M" --run-id $R --n 50 --workers 1 --max-tokens-base 6000 --max-tokens-cont 800)
  run "${C[@]}" --scenario cli_flag_copy --from-run $FROM --conditions cmp_note_flag
  run "${C[@]}" --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
done 2>&1 | tee -a results/score_logs/kimi_fill.log
echo "done $(date)" | tee -a results/score_logs/kimi_fill.log
