#!/bin/bash
# IP-578: Stage 0 Accuracy Gate -> Multi-Domain Recipe Blend -> Parallel 8-GPU Tier 1 & Tier 2 EXL3 Conversions
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${WORK_DIR:-$PWD/work}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$REPO_ROOT/scripts}"
S125_SAFETENSORS="${S125_SAFETENSORS:-$W/s125.safetensors}"
BMAIN_TSV="${BMAIN_TSV:-$W/bmain.tsv}"
PUBLIC_COUNTS="${PUBLIC_COUNTS:-$W/traces/public_expert_counts.tsv}"
mkdir -p "$W/logs" "$W/traces" "$W/recipes" "$W/work_tier1" "$W/work_tier2" "$W/out_tier1" "$W/out_tier2"
exec > >(tee -a "$W/logs/pipeline.log") 2>&1

echo "== IP-578 PIPELINE START $(date -u +%FT%TZ)"
unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE || true
export HF_HOME="$W/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1

# 1. Attach calibrated s125 MTP shard (model-00015-mtp-s125.safetensors) to hf-base
if ! grep -q "model-00015-mtp-s125.safetensors" "$W/hf-base/model.safetensors.index.json"; then
  echo "== Attaching calibrated s125 MTP shard to hf-base..."
  python3 "$SCRIPTS_DIR/inject_calibrated_mtp.py" attach-hf \
    --hf-dir "$W/hf-base" \
    --mtp-shard "$W/model-00015-mtp-s125.safetensors" \
    --mtp-depth 3
fi

# 2. Generate 100% public self-sampled calibration trace (GPUs 0..6 sharded across 7 single-GPU EXL3 workers)
#    and disjoint held-out qbench evaluation trace with tool calls (GPU 7 single-GPU EXL3 worker) IN PARALLEL!
if [ ! -f "$W/traces/cal_trace.safetensors" ] || [ ! -f "$W/traces/eval_trace.json" ]; then
  echo "== Generating self-sampled calibration trace (GPUs 0..6) & disjoint held-out eval trace (GPU 7) via sc_4.12bpw..."
  python3 "$SCRIPTS_DIR/fast_traces.py" \
    --exllamav3-dir "$W/exllamav3" \
    --sampler-model "$W/controls/sc_4.12bpw" \
    --traces-dir "$W/traces" \
    --logs-dir "$W/logs" \
    --cal-rows 256 --cal-cols 2048 \
    --eval-min-tokens 36000
  echo "== Trace generation complete $(date -u +%FT%TZ)"
fi

# 3. Stage 0a: Profile cross-domain router counts on public cal_trace vs bmain.tsv & build blended multi-domain recipes
if [ ! -f "$PUBLIC_COUNTS" ]; then
  echo "== Stage 0a: Profiling cross-domain router counts..."
  CUDA_VISIBLE_DEVICES=0 python3 "$SCRIPTS_DIR/stage0_gate.py" router-profile \
    --exllamav3-dir "$W/exllamav3" \
    --model-dir "$W/hf-base" \
    --cal-trace "$W/traces/cal_trace.safetensors" \
    --bmain "$BMAIN_TSV" \
    --out-tsv "$PUBLIC_COUNTS" \
    --max-rows 96 --max-cols 2048
fi

echo "== Rebuilding multi-domain blended EXL3 YAML recipes..."
python3 "$SCRIPTS_DIR/build_exl3_recipes.py" \
  --bmain "$BMAIN_TSV" \
  --public-counts "$PUBLIC_COUNTS" \
  --public-weight 0.50 \
  --out-dir "$W/recipes"

# 4. Stage 0b: Fast Go/No-Go Equal-Byte Real EXL3 Pilot Gate across all 8 Blackwell GPUs!
if [ ! -f "$W/traces/stage0_pilot_ab.json" ]; then
  echo "== Stage 0b: Running equal-byte real EXL3 4-block + lm_head A/B accuracy gate across 8 GPUs..."
  python3 "$SCRIPTS_DIR/stage0_gate.py" pilot-ab \
    --exllamav3-dir "$W/exllamav3" \
    --model-dir "$W/hf-base" \
    --cal-trace "$W/traces/cal_trace.safetensors" \
    --eval-trace "$W/traces/eval_trace.json" \
    --recipe-a "$W/recipes/recipe_tier1_tf.yaml" \
    --out-json "$W/traces/stage0_pilot_ab.json" \
    --devices 0,1,2,3,4,5,6,7
fi
echo "== STAGE 0 PASSED $(date -u +%FT%TZ) =="

# 5. Stage 3: Full Parallel 8-GPU EXL3 Conversions (4 GPUs per Tier, -cb mul1, -mae 0.01, -cpi 120)
echo "== Launching Tier 1 (GPUs 0,1,2,3) and Tier 2 (GPUs 4,5,6,7) full conversions concurrently..."

run_tier1() {
  if [ -f "$W/out_tier1/config.json" ] && [ -f "$W/out_tier1/model.safetensors.index.json" ]; then
    echo "Tier 1 already compiled."
    return 0
  fi
  if [ -f "$W/work_tier1/ckpt/job.json" ] && [ "$(python3 -c "import json; print(json.load(open('$W/work_tier1/ckpt/job.json')).get('next_module_idx',0))")" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 "$W/exllamav3/convert.py" \
      -w "$W/work_tier1" --resume -d 0,1,2,3 -cpi 120
  else
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 "$W/exllamav3/convert.py" \
      -i "$W/hf-base" -w "$W/work_tier1" -o "$W/out_tier1" \
      -rcp "$W/recipes/recipe_tier1_tf.yaml" \
      -cd "$W/traces/cal_trace.safetensors" -cr 256 -cc 2048 \
      -cb mul1 -hb 8 -mb 3 -vb 6 -hq 2 -mae 0.01 \
      -d 0,1,2,3 -cpi 120
  fi
  # Create BF16-restored s125 MTP overlay copy (out_tier1_s125bf16) or restore directly after comparing!
  python3 "$SCRIPTS_DIR/inject_calibrated_mtp.py" restore-s125-bf16 \
    --exl3-dir "$W/out_tier1" \
    --s125 "$S125_SAFETENSORS"
}

run_tier2() {
  if [ -f "$W/out_tier2/config.json" ] && [ -f "$W/out_tier2/model.safetensors.index.json" ]; then
    echo "Tier 2 already compiled."
    return 0
  fi
  if [ -f "$W/work_tier2/ckpt/job.json" ] && [ "$(python3 -c "import json; print(json.load(open('$W/work_tier2/ckpt/job.json')).get('next_module_idx',0))")" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES=4,5,6,7 python3 "$W/exllamav3/convert.py" \
      -w "$W/work_tier2" --resume -d 0,1,2,3 -cpi 120
  else
    CUDA_VISIBLE_DEVICES=4,5,6,7 python3 "$W/exllamav3/convert.py" \
      -i "$W/hf-base" -w "$W/work_tier2" -o "$W/out_tier2" \
      -rcp "$W/recipes/recipe_tier2_24g.yaml" \
      -cd "$W/traces/cal_trace.safetensors" -cr 256 -cc 2048 \
      -cb mul1 -hb 6 -mb 2 -vb 6 -hq 2 -mae 0.01 \
      -d 0,1,2,3 -cpi 120
  fi
  python3 "$SCRIPTS_DIR/inject_calibrated_mtp.py" restore-s125-bf16 \
    --exl3-dir "$W/out_tier2" \
    --s125 "$S125_SAFETENSORS"
}

run_tier1 > "$W/logs/tier1.log" 2>&1 &
p_t1=$!
run_tier2 > "$W/logs/tier2.log" 2>&1 &
p_t2=$!

wait "$p_t1"
echo "== TIER 1 COMPLETE $(date -u +%FT%TZ) =="
wait "$p_t2"
echo "== TIER 2 COMPLETE $(date -u +%FT%TZ) =="
echo "== IP-578 CONVERSIONS ALL DONE $(date -u +%FT%TZ) =="
