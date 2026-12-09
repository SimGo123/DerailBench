#!/usr/bin/env bash
# Score grid for one model on a vLLM server (VLLM_BASE_URL / VLLM_API_KEY): the 8 named-key cells (n=50 natural turns
# each), then the calendar comma condition up to exactly 1000 continuations (natural turns of the calendar run +
# passes on them). Same structure as scripts/run_or_score.sh.
#   bash scripts/run_vllm_score.sh <served model name> <run tag> [extra derailbench.run args]
#   e.g. bash scripts/run_vllm_score.sh Qwen4-35B-A3B q435b --token-prefill
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
NAME="$1"; T="$2"; R=score_${T}_n50
shift 2  # any further args go to every derailbench.run call (e.g. --token-prefill)
C=(--model "vllm | $NAME" --workers ${WORKERS:-16} --max-tokens-base 8000 --max-tokens-cont 1500 "$@")
{
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario workflow_args_copy --conditions cmp_fixed_key
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario workflow_args_keyablation --conditions key_pre_run
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario json_copy_calendar \
  --conditions key_preflight_note key_pre_run extra_json_field
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario cli_flag_copy --conditions cmp_note_flag cmp_fixed_flag
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
# comma passes until exactly 1000: full passes over the usable calendar turns, the last one only as far as needed
uv run python - "$R" "$NAME" <<'PY' > results/score_logs/vllm_comma_plan_$T.txt
import json, glob, sys
run, model = sys.argv[1], sys.argv[2].replace("/", "__")
ok = [int(f[-8:-5]) for f in sorted(glob.glob(f"results/{run}/{model}/json_copy_calendar/sample_*.json"))
      if "extra_json_field" in json.load(open(f))["conditions"]]
need = 1000 - len(ok)
full, rest = divmod(need, len(ok))
print(full, (ok[rest - 1] + 1) if rest else 0)
PY
read FULL LASTN < results/score_logs/vllm_comma_plan_$T.txt
for i in $(seq -w 1 $FULL); do
  uv run python -m derailbench.run "${C[@]}" --n 50 --run-id ${T}_comma_p$i --scenario json_copy_calendar --from-run $R \
    --conditions extra_json_field
done
if [ "$LASTN" -gt 0 ]; then
  uv run python -m derailbench.run "${C[@]}" --n $LASTN --run-id ${T}_comma_p$((10#$FULL + 1)) --scenario json_copy_calendar \
    --from-run $R --conditions extra_json_field
fi
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/vllm_$T.log
