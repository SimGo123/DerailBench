#!/usr/bin/env bash
# Kimi K3.1 Pro, calendar, comma only (extra_json_field: just `, "` planted), like claude45_comma_p01..p24 for Opus 4.5.
# Each pass reuses the 50 K3.1 Pro calendar natural turns of kimi31_cmp_n50 -> 50 continuations; 26 passes = 1300.
# Sequential (one Moonshot rate limit); every pass is run twice so rate-limited samples get a retry.
#   tmux new -s kimi31_comma 'bash scripts/run_kimi31_comma.sh'
set -u
cd "$(dirname "$0")/.."
M="kimi | kimi-k3.1-pro"
mkdir -p results/kimi31_comma_logs
for i in $(seq -w ${FIRST:-1} ${LAST:-26}); do
  for try in 1 2; do
    echo "=== pass $i try $try $(date) ==="
    uv run python -m derailbench.run --model "$M" --run-id kimi31_comma_p$i --n 50 --workers 1 \
      --max-tokens-base 6000 --max-tokens-cont 800 \
      --scenario json_copy_calendar --from-run kimi31_cmp_n50 --conditions extra_json_field
  done
done 2>&1 | tee -a results/kimi31_comma_logs/run.log
echo "done $(date)" | tee -a results/kimi31_comma_logs/run.log
