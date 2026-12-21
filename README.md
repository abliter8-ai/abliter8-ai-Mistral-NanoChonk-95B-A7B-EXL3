<div align="center">

# abliter8-ai · Mistral NemoChonk-Nano 95B-A7B GSQ-RCO EXL3 Recipes &amp; Patches

**Deterministic GSQ-RCO per-expert EXL3 recipes, calibration/MTP tooling, TensorFold patchset, and empirical routing counts for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).**

![License](https://img.shields.io/badge/Licence-MITNC--1.0-FF093A?style=for-the-badge)
![Format](https://img.shields.io/badge/ExLlamaV3-mul1_Mixed--Width-FF093A?style=for-the-badge&labelColor=0D0D0D)
![Vision](https://img.shields.io/badge/Pixtral_Vision-Included-FF093A?style=for-the-badge&labelColor=0D0D0D)

</div>

---

This repository holds the exact quantization recipes, calibration/qualification scripts, empirical router counts, and runtime patchset used to build the public **`abliter8-ai` NemoChonk-Nano 95B-A7B GSQ-RCO EXL3** checkpoints (`3.16 bpw`, `3.02 bpw`, and `2.18 bpw`) and verified with [`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty).

## Published Checkpoints &amp; Links

- **3.16 bpw (Tier 1 v2 — recommended quality/speed):** [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) · [PEFT LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA)
- **3.02 bpw (Tier 1):** [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) · [PEFT LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA)
- **2.18 bpw (Tier 2 — `16–24 GB` VRAM / `32 GB` UMA):** [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) · [PEFT LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA)
- **One-command runtime installer:** [`abliter8-ai/euroKitty`](https://github.com/abliter8-ai/euroKitty)
- **Cross-hardware benchmarks &amp; quality report:** [Interactive Showcase](https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html)

## Tier Recipes (`recipes/`)

All recipes target ExLlamaV3 `-cb mul1` (`28,984` linear tensors across `40` transformer blocks / `28` routed MoE layers × `512` experts, with `w1`/`w2` rates tied per expert and dense mixer Q/K/V/O-gate projections tied for fused kernels):

| Tier | Recipe File | Overall bpw | Head Bits | Expert Distribution (`14,336` pairs) | Text / +MTP Footprint | WikiText-2 Mean / Med KLD vs Master |
|---|---|---:|---:|---|---:|---:|
| **Tier 1 v2** | [`recipes/recipe_tier1_v2_25floor.yaml`](recipes/recipe_tier1_v2_25floor.yaml) | **`3.1558`** | `6` | `46%` @ `2.5` · `16%` @ `3.0` · `18%` @ `3.5` · `20%` @ `4.0` (zero `2.0` tail) | `35.23 GiB` / `36.51 GiB` | **`0.02747`** / **`0.01042`** |
| **Tier 1** | [`recipes/recipe_tier1_tf.yaml`](recipes/recipe_tier1_tf.yaml) | `3.0207` | `8` | `28%` @ `2.0` · `18%` @ `2.5` · `16%` @ `3.0` · `18%` @ `3.5` · `20%` @ `4.0` | `33.95 GiB` / `35.23 GiB` | `0.03710` / `0.01272` |
| **Tier 2** | [`recipes/recipe_tier2_24g.yaml`](recipes/recipe_tier2_24g.yaml) | `2.1833` | `6` | `86%` @ `2.0` · `10%` @ `2.5` · `4%` @ `3.0` | `24.64 GiB` / `25.55 GiB` | `0.09320` / `0.04047` |

## Repository Structure

```text
├── recipes/
│   ├── recipe_tier1_v2_25floor.yaml   # Final 3.16 bpw ExLlamaV3 -rcp recipe
│   ├── recipe_tier1_tf.yaml           # Final 3.02 bpw ExLlamaV3 -rcp recipe
│   ├── recipe_tier2_24g.yaml          # Final 2.18 bpw ExLlamaV3 -rcp recipe
│   └── recipe_summary.json            # Exact bit-width histograms and MiB/GiB totals
├── data/
│   ├── public_expert_counts.tsv       # Public 196,608-token multi-domain expert routing counts
│   ├── router_stability.json          # Cross-domain router rank correlation stats
│   └── stage0_pilot_ab.json           # 4-block Stage 0 equal-byte KLD pilot gate output
├── scripts/
│   ├── build_exl3_recipes.py          # Deterministic per-tensor EXL3 mul1 recipe generator
│   ├── fast_traces.py                 # Multi-GPU calibration & evaluation trace generator
│   ├── stage0_gate.py                 # Stage 0 router profiling + 4-block A/B KLD gate
│   ├── inject_calibrated_mtp.py       # s125 calibrated MTP packer + lossless BF16 overlay restorer
│   ├── qualify_tier1_v2.py            # Parallel 4-GPU qbench / TensorFold / functional gate
│   ├── run_qualification.py           # Full cross-tier qbench & TensorFold benchmark runner
│   ├── run_stage0_and_convert.sh      # End-to-end Stage 0 + parallel Tier 1 / Tier 2 build script
│   └── run_tier1_v2.sh                # End-to-end Tier 1 v2 build + qualification pipeline
└── patches/
    └── tensorfold_nemochonk_exl3.patch  # TensorFold mixed-width EXL3 + s125 MTP kernel patch
```

## Reproduction Guide

### 1. Generate EXL3 YAML Recipes

The exact recipes used for the published Hugging Face checkpoints are committed in `recipes/`. Those final YAMLs blended our internal decode/prompt routing counts (`0.50` weight) with the public multi-domain calibration trace [`data/public_expert_counts.tsv`](data/public_expert_counts.tsv) (`0.50` weight).

To re-generate public-only mixed-width recipes directly from [`data/public_expert_counts.tsv`](data/public_expert_counts.tsv) (or supply your own `--bmain` TSV to blend):

```bash
python3 scripts/build_exl3_recipes.py \
  --public-counts data/public_expert_counts.tsv \
  --out-dir ./rebuilt-recipes
```

### 2. Attach Calibrated `s125` MTP & Run ExLlamaV3 Conversion

1. Download the calibrated BF16 `s125` MTP overlay from Hugging Face (`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`, file `drafters/c4-mtp-d5-s125.safetensors`, SHA-256 `bf401d55587c730d04a89aadeac1d36f96f7ec5501fdc7395885f8bb63069132`) and Stage 0 base weights (`mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`).
2. Attach the calibrated MTP head shard before quantization:

```bash
python3 scripts/inject_calibrated_mtp.py pack-hf \
  --s125 ./c4-mtp-d5-s125.safetensors \
  --consolidated-dir ./mistral-base \
  --out ./model-00015-mtp-s125.safetensors

python3 scripts/inject_calibrated_mtp.py attach-hf \
  --hf-dir ./hf-base \
  --mtp-shard ./model-00015-mtp-s125.safetensors \
  --mtp-depth 3
```

3. Generate a self-sampled calibration trace (`scripts/fast_traces.py`) and run `exllamav3/convert.py` with the target recipe (`-cb mul1 -hb 6 -mb 3 -vb 6 -hq 2 -mae 0.01` for Tier 1 v2):

```bash
python3 exllamav3/convert.py \
  -i ./hf-base -w ./work_tier1_v2 -o ./out_tier1_v2 \
  -rcp recipes/recipe_tier1_v2_25floor.yaml \
  -cd ./traces/cal_trace.safetensors -cr 256 -cc 2048 \
  -cb mul1 -hb 6 -mb 3 -vb 6 -hq 2 -mae 0.01
```

4. Restore the lossless BF16 `s125` MTP overlay (`mtp-s125-bf16-overlay.safetensors` / dual index) and normalise `config.json`:

```bash
python3 scripts/inject_calibrated_mtp.py restore-s125-bf16 \
  --exl3-dir ./out_tier1_v2 \
  --s125 ./c4-mtp-d5-s125.safetensors

python3 scripts/inject_calibrated_mtp.py fix-hf-config \
  --exl3-dir ./out_tier1_v2 \
  --bpw 3.1558
```

See `scripts/run_tier1_v2.sh` and `scripts/run_stage0_and_convert.sh` for the complete automated multi-GPU pipelines.

## Licence &amp; Upstream Notices

- **Repository scripts, recipes, and docs (`abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3`):** Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [`LICENSE`](LICENSE).
- **Patches &amp; upstream dependencies:** [`patches/tensorfold_nemochonk_exl3.patch`](patches/tensorfold_nemochonk_exl3.patch) applies cleanly to [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`Apache-2.0`); [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) is `MIT`; derived weights remain under the **Mistral 5 Ecosystem Open-Weight Licence** (Attribution: `2026 - Mistral`).
