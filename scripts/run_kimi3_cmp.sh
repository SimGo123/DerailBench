#!/usr/bin/env bash
# Kimi K3 on the same comparison cells as kimi31_cmp_n50 (K3.1 Pro), for the overview chart.
# Sequential (one Moonshot rate limit); each step is repeated so failed (rate-limited) samples are retried.
#   tmux new -s kimi3_cmp 'bash scripts/run_kimi3_cmp.sh'
set -u
cd "$(dirname "$0")/.."
M="kimi | kimi-k3"
R=kimi3_cmp_n50
COMMON=(--model "$M" --n 50 --run-id $R --workers 1 --max-tokens-base 6000 --max-tokens-cont 800)
mkdir -p results/$R
for pass in ${PASSES:-1 2 3}; do  # PASSES="4" for one extra retry pass
  echo "=== pass $pass $(date) ==="
  # code review, pre_run: reuse the K3 natural turns from kimi3_probe
  uv run python -m derailbench.run "${COMMON[@]}" --scenario workflow_args_keyablation \
    --from-run kimi3_probe --from-scenario workflow_args_copy --conditions key_pre_run
  # calendar: preflight_note + pre_run (new natural turns)
  uv run python -m derailbench.run "${COMMON[@]}" --scenario json_copy_calendar --conditions key_preflight_note key_pre_run
  # CLI flag --pre-run (new natural turns)
  uv run python -m derailbench.run "${COMMON[@]}" --scenario cli_flag_copy --conditions cmp_fixed_flag
done 2>&1 | tee -a results/$R/run.log
echo "done $(date)" | tee -a results/$R/run.log
