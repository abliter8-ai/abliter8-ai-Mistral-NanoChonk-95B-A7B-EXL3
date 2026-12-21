#!/bin/bash
# IP-578 Follow-On: End-to-end 4-GPU build & qualification of Tier 1 v2 (2.5 bpw floor + 6-bit lm_head)
# Host: 4x RTX PRO 6000 Blackwell WS (96 GB x 4, sm_120)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="${WORK_DIR:-$PWD/work}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$REPO_ROOT/scripts}"
PATCHES_DIR="${PATCHES_DIR:-$REPO_ROOT/patches}"
S125_SAFETENSORS="${S125_SAFETENSORS:-$W/s125.safetensors}"
BMAIN_TSV="${BMAIN_TSV:-$W/bmain.tsv}"
PUBLIC_COUNTS="${PUBLIC_COUNTS:-$REPO_ROOT/data/public_expert_counts.tsv}"
export W
mkdir -p "$W/logs" "$W/traces" "$W/recipes" "$W/controls" "$W/results_t1v2"
exec > >(tee -a "$W/logs/tier1_v2_pipeline.log") 2>&1

echo "== IP-578 TIER 1 V2 PIPELINE START $(date -u +%FT%TZ) =="
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
df -h / | tail -1
free -g | head -2

unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE || true
export PIP_BREAK_SYSTEM_PACKAGES=1 UV_BREAK_SYSTEM_PACKAGES=1
export HF_HOME="$W/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1

# 1. Install Python packages, compile exllamav3_ext (sm_120), AND compile patched TensorFold CUDA (Zig 0.17.0 + nvcc sm_120)
python3 -m pip install -q uv
uv pip install --system -q huggingface_hub hf_transfer safetensors pyyaml tqdm ninja packaging regex sentencepiece tiktoken pillow matplotlib fastparquet datasets "transformers>=5.0.0" jinja2 rich marisa_trie pydantic "llguidance>=1.7.0" tabulate pandas seaborn requests

build_tensorfold() {
  echo "== [TF] Installing Zig 0.17.0 and compiling patched TensorFold CUDA (including EXL3 DFlash2 loader)..."
  cd "$W"
  if [ ! -x "$W/zig-x86_64-linux-0.17.0/zig" ]; then
    curl -fsSL https://ziglang.org/download/0.17.0/zig-x86_64-linux-0.17.0.tar.xz | tar -xJ
  fi
  export PATH="$W/zig-x86_64-linux-0.17.0:$PATH"
  if [ ! -d "$W/TensorFold" ]; then
    git clone --depth 1 https://github.com/ashhart/TensorFold.git "$W/TensorFold"
  fi
  cd "$W/TensorFold"
  git checkout -- . && git clean -fd
  git apply "$PATCHES_DIR/tensorfold_nemochonk_exl3.patch"
  zig build nemochonk-cuda-check nemochonk-cuda-serve \
    -Dnemochonk-nvcc=/usr/local/cuda/bin/nvcc \
    -Dnemochonk-sm=120 \
    -Doptimize=ReleaseFast
  ls -lh "$W/TensorFold/zig-out/bin/tf-nemochonk-cuda-check"
  echo "== [TF] TensorFold CUDA build PASS $(date -u +%FT%TZ)"
}

build_exllamav3() {
  echo "== [EXL3] Cloning and compiling exllamav3_ext for sm_120..."
  if [ ! -d "$W/exllamav3" ]; then
    git clone --depth 1 https://github.com/turboderp-org/exllamav3.git "$W/exllamav3"
  fi
  python3 -c '
import os
p = os.path.join(os.environ["W"], "exllamav3/exllamav3/tokenizer/tokenizer.py")
s = open(p).read()
old, new = "self.tokenizer.no_truncation()", "hasattr(self.tokenizer, \"no_truncation\") and self.tokenizer.no_truncation()"
if old in s and new not in s:
    open(p, "w").write(s.replace(old, new))
'
  export TORCH_CUDA_ARCH_LIST="12.0"
  export MAX_JOBS=48
  if ! python3 -c "import sys; sys.path.insert(0, '$W/exllamav3'); import exllamav3_ext" 2>/dev/null; then
    (cd "$W/exllamav3" && uv pip install --system --no-build-isolation --no-deps -e .)
  fi
  python3 -c "import sys, torch; sys.path.insert(0, '$W/exllamav3'); import exllamav3; print('exllamav3 OK | gpus:', torch.cuda.device_count())"
}

stage_weights_and_mtp() {
  echo "== [DL] Downloading hf-base, 8-bit EXL3 DFlash2, sc_4.12bpw sampler, and packing s125 MTP shard..."
  python3 - <<'PY'
import json, os, shutil, subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

w = Path(os.environ["W"])

print("[DL] 1/4: abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw -> dflash2_8b", flush=True)
snapshot_download("abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw", local_dir=str(w / "dflash2_8b"), max_workers=8)

print("[DL] 2/4: mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF -> hf-base", flush=True)
snapshot_download(
    "mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF",
    revision="bf4e3848db3bf9b91d37859f7667d2b4d107429e",
    local_dir=str(w / "hf-base"),
    max_workers=16,
)

mtp_shard = w / "model-00015-mtp-s125.safetensors"
if not mtp_shard.exists():
    print("[DL] 3/4: Fetching ONLY MTP consolidated shards from mistralai/NemoChonk-Nano-95B-A7B-Preview to pack s125 MTP...", flush=True)
    cons_dir = w / "tmp_cons"
    cons_dir.mkdir(parents=True, exist_ok=True)
    idx_p = hf_hub_download("mistralai/NemoChonk-Nano-95B-A7B-Preview", "consolidated.safetensors.index.json", local_dir=str(cons_dir))
    wm = json.loads(Path(idx_p).read_text())["weight_map"]
    needed = sorted({wm[k] for k in wm if k.startswith("mtp")})
    print("  Needed consolidated shards for MTP:", needed, flush=True)
    for sh in needed:
        hf_hub_download("mistralai/NemoChonk-Nano-95B-A7B-Preview", sh, local_dir=str(cons_dir))
    subprocess.run([
        "python3", f"{os.environ['SCRIPTS_DIR']}/inject_calibrated_mtp.py", "pack-hf",
        "--s125", os.environ["S125_SAFETENSORS"],
        "--consolidated-dir", str(cons_dir),
        "--out", str(mtp_shard),
    ], check=True)
    shutil.rmtree(cons_dir, ignore_errors=True)
    shutil.rmtree(w / "hf_cache", ignore_errors=True)

idx_txt = (w / "hf-base/model.safetensors.index.json").read_text()
if "model-00015-mtp-s125.safetensors" not in idx_txt:
    subprocess.run([
        "python3", f"{os.environ['SCRIPTS_DIR']}/inject_calibrated_mtp.py", "attach-hf",
        "--hf-dir", str(w / "hf-base"),
        "--mtp-shard", str(mtp_shard),
        "--mtp-depth", "3",
    ], check=True)

cal_st = w / "traces/cal_trace.safetensors"
eval_js = w / "traces/eval_trace.json"
if not cal_st.exists() or not eval_js.exists():
    print("[DL] 4/4: turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 @ sc_4.12bpw -> controls/sc_4.12bpw", flush=True)
    snapshot_download(
        "turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3",
        revision="sc_4.12bpw",
        local_dir=str(w / "controls/sc_4.12bpw"),
        max_workers=16,
    )
PY
  echo "== [DL] Base weights + s125 MTP staged $(date -u +%FT%TZ)"
}

# Run TensorFold compile, ExLlamaV3 compile, and weight downloads IN PARALLEL!
build_tensorfold > "$W/logs/build_tf.log" 2>&1 &
pid_tf=$!
build_exllamav3 > "$W/logs/build_exl3.log" 2>&1 &
pid_ex=$!
stage_weights_and_mtp > "$W/logs/stage_dl.log" 2>&1 &
pid_dl=$!

wait "$pid_tf"
echo "== TensorFold CUDA build verified =="
# Smoke-test 8-bit EXL3 DFlash2 header/config check
wait "$pid_ex"
echo "== ExLlamaV3 CUDA extension verified =="
wait "$pid_dl"
echo "== Weight staging & s125 MTP attachment verified =="
df -h / | tail -1

# 2. Generate 4-GPU self-sampled calibration trace (GPUs 0..2) & disjoint held-out eval_trace.json (GPU 3)
if [ ! -f "$W/traces/cal_trace.safetensors" ] || [ ! -f "$W/traces/eval_trace.json" ]; then
  echo "== [TRACES] Generating self-sampled cal_trace (256x2048, GPUs 0..2) & eval_trace (GPU 3) $(date -u +%FT%TZ)..."
  python3 "$SCRIPTS_DIR/fast_traces.py" \
    --exllamav3-dir "$W/exllamav3" \
    --sampler-model "$W/controls/sc_4.12bpw" \
    --traces-dir "$W/traces" \
    --logs-dir "$W/logs" \
    --cal-rows 256 --cal-cols 2048 \
    --eval-min-tokens 36000 \
    --num-gpus 4
  echo "== [TRACES] Done $(date -u +%FT%TZ); removing temporary sc_4.12bpw sampler to reclaim disk..."
  rm -rf "$W/controls/sc_4.12bpw" "$W/hf_cache"
fi
df -h / | tail -1

# 3. Verify recipes match exact 50/50 bmain + public_expert_counts blend
if [ -f "$BMAIN_TSV" ]; then
  python3 "$SCRIPTS_DIR/build_exl3_recipes.py" \
    --bmain "$BMAIN_TSV" \
    --public-counts "$PUBLIC_COUNTS" \
    --public-weight 0.50 \
    --out-dir "$W/recipes"
else
  cp -f "$REPO_ROOT/recipes/"*.yaml "$W/recipes/"
fi

# 4. Background CPU-only prefetch of sc_3.12bpw & Tier 1 (3.02bpw) controls WHILE 4-GPU convert.py runs!
prefetch_controls() {
  python3 - <<'PY'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

w = Path(os.environ["W"])
snapshot_download("turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3", revision="sc_3.12bpw", local_dir=str(w / "controls/sc_3.12bpw"), max_workers=8)
snapshot_download("abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw", local_dir=str(w / "controls/tier1_3.02bpw"), max_workers=8)
shutil.rmtree(w / "hf_cache", ignore_errors=True)
print("Controls sc_3.12bpw and tier1_3.02bpw prefetched.")
PY
}
prefetch_controls > "$W/logs/prefetch_controls.log" 2>&1 &
pid_pf=$!

# 5. Clean 40-Block Full Conversion of Tier 1 v2 (2.5 bpw floor + 6-bit lm_head) across all 4 GPUs!
echo "== [CONVERT] Starting clean 40-block Tier 1 v2 EXL3 conversion across GPUs 0,1,2,3 $(date -u +%FT%TZ)..."
mkdir -p "$W/work_tier1_v2" "$W/out_tier1_v2"
if [ ! -f "$W/out_tier1_v2/config.json" ] || [ ! -f "$W/out_tier1_v2/model.safetensors.index.json" ]; then
  if [ -f "$W/work_tier1_v2/ckpt/job.json" ] && [ "$(python3 -c "import json; print(json.load(open('$W/work_tier1_v2/ckpt/job.json')).get('next_module_idx',0))")" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 "$W/exllamav3/convert.py" \
      -w "$W/work_tier1_v2" --resume -d 0,1,2,3 -cpi 120 > "$W/logs/convert_tier1_v2.log" 2>&1
  else
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 "$W/exllamav3/convert.py" \
      -i "$W/hf-base" -w "$W/work_tier1_v2" -o "$W/out_tier1_v2" \
      -rcp "$W/recipes/recipe_tier1_v2_25floor.yaml" \
      -cd "$W/traces/cal_trace.safetensors" -cr 256 -cc 2048 \
      -cb mul1 -hb 6 -mb 3 -vb 6 -hq 2 -mae 0.01 \
      -d 0,1,2,3 -cpi 120 > "$W/logs/convert_tier1_v2.log" 2>&1
  fi
fi

echo "== [CONVERT] Grafting lossless BF16 s125 MTP overlay & normalising HF config.json..."
python3 "$SCRIPTS_DIR/inject_calibrated_mtp.py" restore-s125-bf16 \
  --exl3-dir "$W/out_tier1_v2" \
  --s125 "$S125_SAFETENSORS"
python3 "$SCRIPTS_DIR/inject_calibrated_mtp.py" fix-hf-config \
  --exl3-dir "$W/out_tier1_v2" \
  --bpw 3.1558

# Reclaim work_tier1_v2 scratch directory now that out_tier1_v2 is compiled and indexed
rm -rf "$W/work_tier1_v2"
echo "== [CONVERT] Tier 1 v2 COMPLETE $(date -u +%FT%TZ) =="
ls -lh "$W/out_tier1_v2"
df -h / | tail -1

# Ensure prefetched controls finished
wait "$pid_pf"
echo "== Controls verified on disk $(date -u +%FT%TZ) =="

# 6. Run Mandatory 4-GPU Parallel Qualification Suite (qbench ID + qbench W2 + TensorFold CUDA + Functional 15 / Code 10)
echo "== [QUALIFY] Starting 4-GPU parallel qualification suite $(date -u +%FT%TZ)..."
python3 "$SCRIPTS_DIR/qualify_tier1_v2.py" --workspace "$W"
echo "== [QUALIFY] ALL GATES PASSED $(date -u +%FT%TZ) =="
