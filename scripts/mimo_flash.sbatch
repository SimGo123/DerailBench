#!/usr/bin/env bash
# MiMo-V2.6-Flash-MOPD on 4x H100-80GB: vLLM server + derailbench client in one job.
# No OpenRouter host continues a planted cut (tested 2026-12-02), so it is self-hosted: vLLM's
# continue_final_message path, thinking resent in the `reasoning` field (same as DeepSeek V4.1 Flash / Qwen3.8).
#
#   BIG=<large storage dir> sbatch --partition=<GPU partition> scripts/mimo_flash.sbatch    # from the repo root
#
# Steps: 1. serve  2. smoke (2 natural turns): thinking must be parsed, resent thinking must reach the prompt,
# continuations must not restart with "<tool_call>"; on failure the job stops here  3. 8 cells + calendar comma.
#SBATCH --job-name=mimo_flash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --time=08:00:00
#SBATCH --output=results/score_logs/mimo_flash_%j.log
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p results/score_logs

HF_MODEL=XiaomiMiMo/MiMo-V2.6-Flash-MOPD
NAME=MiMo-V2.6-Flash-MOPD           # served model name = results dir name
PORT=8000
# vLLM from Xiaomi's MiMo image via apptainer (no vLLM module/venv on the cluster). Pull it and the weights
# (~190 GB) on the login node first: compute nodes may have no internet.
# Both go to BIG, a directory on large fast storage (a home quota is usually too small).
#   apptainer pull $BIG/containers/vllm-mimo.sif docker://vllm/vllm-openai:mimo-v26-cu129
#   HF_HOME=$BIG/hf_cache uvx --from huggingface_hub hf download XiaomiMiMo/MiMo-V2.6-Flash-MOPD
BIG=${BIG:?set BIG to a directory on large storage (BIG=... sbatch ...)}
SIF=${SIF:-$BIG/containers/vllm-mimo.sif}
export HF_HOME=${HF_HOME:-$BIG/hf_cache} HF_HUB_OFFLINE=1
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$BIG/apptainer_cache}
[ -f "$SIF" ] || { echo "missing $SIF (apptainer pull, see top)"; exit 1; }

# DeepGEMM off: its runtime JIT (nvcc) fails inside the container; vLLM falls back to its
# CUTLASS/Triton FP8 kernels. Writable JIT/compile caches in BIG in case anything else compiles at startup.
JIT=$BIG/jit_cache; mkdir -p "$JIT"
apptainer exec --nv --bind "$HF_HOME","$JIT" \
  --env HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,VLLM_USE_DEEP_GEMM=0,DG_JIT_CACHE_DIR="$JIT/deepgemm",VLLM_CACHE_ROOT="$JIT/vllm",TRITON_CACHE_DIR="$JIT/triton" \
  "$SIF" \
  vllm serve "$HF_MODEL" --served-model-name "$NAME" --port $PORT \
  --tensor-parallel-size 4 --trust-remote-code --gpu-memory-utilization 0.92 --max-model-len 32768 \
  --reasoning-parser mimo --generation-config vllm \
  `# no --tool-call-parser: it moves the <tool_call> text out of content (empty output)` \
  > results/score_logs/mimo_vllm_${SLURM_JOB_ID}.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 120); do  # up to 60 min for download + load
  curl -sf localhost:$PORT/v1/models >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM died, see mimo_vllm_${SLURM_JOB_ID}.log"; exit 1; }
  sleep 30
done
curl -sf localhost:$PORT/v1/models >/dev/null || { echo "vLLM not up after 60 min"; exit 1; }
echo "vLLM up: http://$(hostname):$PORT/v1  $(date)"

export VLLM_BASE_URL=http://localhost:$PORT/v1 VLLM_API_KEY=EMPTY
C=(--model "vllm | $NAME" --workers 8 --max-tokens-base 6000 --max-tokens-cont 800)

# 2. smoke
uv run python -m derailbench.run "${C[@]}" --n 2 --run-id mimo_smoke_vllm --scenario json_copy_calendar \
  --conditions extra_json_field key_pre_run 2>&1 | tee results/score_logs/mimo_smoke_${SLURM_JOB_ID}.log
uv run python - "$NAME" <<'PY' || { echo "SMOKE FAILED: not running the grid"; exit 1; }
import json, glob, sys
fs = glob.glob(f"results/mimo_smoke_vllm/{sys.argv[1]}/json_copy_calendar/sample_*.json")
recs = [json.load(open(f)) for f in fs]
ok = [r for r in recs if r["conditions"]]
think = [len(r["natural"]["thinking"]) for r in recs]
restart = [c["continuation"][:60] for r in ok for c in r["conditions"].values()
           if c["continuation"].lstrip().startswith("<tool_call>")]
print("samples", len(recs), "usable", len(ok), "thinking chars", think, "restarts", restart)
sys.exit(0 if ok and all(think) and not restart else 1)
PY
grep -q "THINKING NOT RENDERED" results/score_logs/mimo_smoke_${SLURM_JOB_ID}.log && {
  echo "SMOKE FAILED: resent thinking not in the prompt"; exit 1; }
echo "smoke ok $(date)"

# 3. the 8 cells (50 natural turns each) + calendar comma to 1000 (50 turns + 19 passes)
R=score_mimof_n50
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario workflow_args_copy --conditions cmp_fixed_key
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario workflow_args_keyablation --conditions key_pre_run
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario json_copy_calendar \
  --conditions key_preflight_note key_pre_run extra_json_field
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario cli_flag_copy --conditions cmp_note_flag cmp_fixed_flag
uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $R --scenario func_arg_copy --conditions cmp_note_kwarg cmp_fixed_kwarg
for i in $(seq -w 1 19); do
  uv run python -m derailbench.run "${C[@]}" --n 50 --run-id mimof_comma_p$i --scenario json_copy_calendar --from-run $R \
    --conditions extra_json_field
done
echo "done $(date)"
