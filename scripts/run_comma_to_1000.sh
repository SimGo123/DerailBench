#!/usr/bin/env bash
# Top up the calendar comma condition to exactly 1000 continuations per model (OpenRouter, partial-mode prefill).
# Each model has 49 usable calendar natural turns, so a full pass adds 49; the last pass covers only the first
# natural turns (--n chosen so exactly 20 of them are usable).
#   bash scripts/run_comma_to_1000.sh q4max|k3or|glm53f
set -u
cd "$(dirname "$0")/.."
mkdir -p results/score_logs
case "$1" in
  q4max)  M="openrouter | qwen/qwen4-max"; X=(); R=score_q4max_n50; P=q4max_comma_p; FULL="10 11 12 13 14 15 16 17 18 19"; LAST=20; NLAST=20 ;;
  k3or)   M="openrouter | moonshotai/kimi-k3"; X=(--or-provider "Moonshot AI"); R=score_k3or_n50; P=k3or_comma_p; FULL=""; LAST=20; NLAST=21 ;;
  glm53f) M="openrouter | z-ai/glm-5.3-flash"; X=(--or-provider "BaseTen"); R=score_glm53f_n50; P=glm53f_comma_p; FULL="10 11 12 13 14 15 16 17 18 19"; LAST=20; NLAST=21 ;;
esac
C=(--model "$M" "${X[@]}" --workers 4 --max-tokens-base 6000 --max-tokens-cont 800
   --scenario json_copy_calendar --from-run $R --conditions extra_json_field)
{
for i in $FULL; do uv run python -m derailbench.run "${C[@]}" --n 50 --run-id $P$i; done
uv run python -m derailbench.run "${C[@]}" --n $NLAST --run-id $P$LAST
echo "done $(date)"
} 2>&1 | tee -a results/score_logs/to1000_$1.log
