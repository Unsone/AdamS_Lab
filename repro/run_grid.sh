#!/usr/bin/env bash
# Six runs, three optimizers. GPUs host independent processes, never DDP.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-data/wikitext103}"
RUNS_DIR="${RUNS_DIR:-runs}"
RESULTS_DIR="${RESULTS_DIR:-repro/results}"
mkdir -p "$RUNS_DIR"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() >= 2' || exit 1
[[ -f "$DATA_DIR/train.bin" && -f "$DATA_DIR/val.bin" && -f "$DATA_DIR/test.bin" && -f "$DATA_DIR/metadata.json" ]] || {
  echo "Prepare raw WikiText-103 first (see README)." >&2; exit 1;
}
run_one() {
  local gpu="$1" optimizer="$2" lr="$3" name="$4"
  local resume=()
  [[ "${RESUME:-0}" == 1 && -f "$RUNS_DIR/$name/checkpoint.pt" ]] && resume=(--resume)
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u repro/train.py \
    --data_dir "$DATA_DIR" --out_dir "$RUNS_DIR/$name" \
    --optimizer "$optimizer" --lr "$lr" --max_iters 3150 \
    --batch_size 32 --block_size 1024 --warmup_iters 63 \
    --eval_interval 250 --seed 1337 --dtype float16 "${resume[@]}" \
    > "$RUNS_DIR/$name.console.log" 2>&1
}
lane() {
  local gpu="$1" optimizer="$2" lr1="$3" name1="$4" lr2="$5" name2="$6"
  local failed=0
  run_one "$gpu" "$optimizer" "$lr1" "$name1" || failed=1
  # An unstable endpoint must not prevent the other endpoint from being tried.
  run_one "$gpu" "$optimizer" "$lr2" "$name2" || failed=1
  if [[ "$gpu" == 0 ]]; then
    run_one "$gpu" adam_s_dynamic 2.5e-3 adam_s_dynamic_lr2.5e-3 || failed=1
  else
    run_one "$gpu" adam_s_dynamic 5e-3 adam_s_dynamic_lr5e-3 || failed=1
  fi
  return "$failed"
}
lane 0 adam 5e-5 adam_lr5e-5 1e-4 adam_lr1e-4 & p0=$!
lane 1 adam_s 2.5e-3 adam_s_lr2.5e-3 5e-3 adam_s_lr5e-3 & p1=$!
status=0
trap 'kill "$p0" "$p1" 2>/dev/null || true' INT TERM
wait "$p0" || status=1
wait "$p1" || status=1
CUDA_VISIBLE_DEVICES=0 "$PYTHON" repro/evaluate_test.py --runs_dir "$RUNS_DIR" --data_dir "$DATA_DIR" || status=1
"$PYTHON" repro/analyze.py --runs_dir "$RUNS_DIR" --out_dir "$RESULTS_DIR" || status=1
exit "$status"
