**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![EXL3 recipes for NemoChonk Nano 95B. Ten of 512 experts are selected for each token in one specialist layer. The positions are illustrative.](./docs/abliter8/hero.png)

# NemoChonk Nano EXL3 recipes

Check, rebuild or adapt the three public EXL3 files of **NemoChonk Nano 95B**. Each recipe gives every specialist network in the model its own precision, so the most used ones keep more of it. You get the exact recipes, the routing counts behind them, the build and test scripts, and the TensorFold patch that runs the files.

The recipe generator runs on any machine with Python 3. A full conversion needs the unquantised weights, ExLlamaV3 and large NVIDIA GPUs. The published recipes also used routing counts that are not in this repository, so a rebuild from the public counts gives the same sizes with a different choice of experts. The TensorFold patch needs a pinned TensorFold commit.

[Source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/tree/7c78ece3ef986a03373e48974c875e3fa1e924f5) · [3.16 bpw file](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) · [3.02 bpw file](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) · [2.18 bpw file](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) · [One-command installer](https://github.com/abliter8-ai/euroKitty) · [Benchmark report](https://artifacts.abliter8.ai/reports/nemochonk-nano-exl3-gsq-rco-results.html)

## Who this is for

Most readers only want to run the model. Use [euroKitty](https://github.com/abliter8-ai/euroKitty), which chooses an engine and a file for your machine, and read the model cards linked above.

This repository is for people who want to check how the files were made, rebuild them, or make a recipe for their own workload. It holds the exact quantisation recipes, the calibration and qualification scripts, the measured routing counts and the runtime patch behind the public **abliter8-ai NemoChonk-Nano 95B-A7B GSQ-RCO EXL3** files.

Some terms:

- **bpw** is bits per weight. A lower number gives a smaller file that follows the original model less closely.
- **EXL3** is the ExLlamaV3 file format.
- NemoChonk Nano is a mixture-of-experts (MoE) model. Each of its 28 routed layers holds 512 small specialist networks, the experts, and each token uses 10 of them.
- **GSQ-RCO** names the two methods behind the bit allocation: Gumbel-Softmax Quantization ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and Riemannian Constrained Optimization ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **MTP** is multi-token prediction: a small draft head that proposes several tokens, which the main model then verifies.

## Which file should I download?

- **3.16 bpw (Tier 1 v2, recommended for quality and speed):** [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw) · [PEFT LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw-Abliteration-LoRA)
- **3.02 bpw (Tier 1):** [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw) · [PEFT LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA)
- **2.18 bpw (Tier 2, for 16–24 GB of video memory or 32 GB of unified memory):** [`abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw`](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw) · [PEFT LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw-Abliteration-LoRA)

All four files were scored in one pass against the unquantised model on WikiText-2 (`wikitext-2-raw-v1`, 20 × 2,048 = 40,960 tokens). Size is the text weight size from the same table. Kullback–Leibler divergence (KLD) measures how far the token probabilities moved from the reference. It cannot tell you how many tasks the model completes.

![The 3.16 bpw file has the lowest median divergence, 0.01042 at 35.31 GiB. The 3.02 bpw file and the uniform 3.12 bpw file follow at a similar size. The 2.18 bpw file is about 10 GiB smaller and diverges about four times as much.](./docs/abliter8/fidelity.png)

| File | Median KLD (median KLD) | Text weights |
| --- | --- | --- |
| 3.16 bpw (Tier 1 v2) | 0.01042 | 35.31 GiB |
| 3.02 bpw (Tier 1) | 0.01272 | 34.03 GiB |
| Uniform 3.12 bpw (turboderp) | 0.01338 | 34.74 GiB |
| 2.18 bpw (Tier 2) | 0.04047 | 24.72 GiB |

The 2.18 bpw file saves about 10.6 GiB and moves the median about four times further from the original model. At about 35 GiB the per-expert recipe has a lower median than the uniform file. Test the file on tasks that matter to you. [Model card, paired KLD table](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw/blob/1f0b101c6df2b07853b446a8d82c9601415f8d0c/README.md)

The median hides the tail. The same pass also reported these WikiText-2 figures:

| File | Median KLD | Mean KLD | Worst 1 % of tokens (p99) |
| --- | ---: | ---: | ---: |
| 3.16 bpw | 0.01042 | 0.02747 | 0.30302 |
| 3.02 bpw | 0.01272 | 0.03710 | 0.43987 |
| 2.18 bpw | 0.04047 | 0.09320 | Not reported |
| Uniform 3.12 bpw (turboderp) | 0.01338 | 0.02529 | 0.20564 |

The uniform file is ahead on the mean and on the worst 1 % of tokens. That is the price of this recipe: 46 % of the experts sit at 2.5 bpw so that the most used experts can keep 3.5 to 4.0 bpw. [The model card explains the trade-off](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.16bpw/blob/1f0b101c6df2b07853b446a8d82c9601415f8d0c/README.md).

## What each recipe stores

All recipes target ExLlamaV3 `-cb mul1`. They cover 28,984 linear tensors across 40 transformer blocks. 28 of those blocks are routed MoE layers with 512 experts each, which gives 14,336 expert pairs. The `w1` and `w2` rates are tied per expert, and the dense mixer Q/K/V/O-gate projections are tied for fused kernels.

| Tier | Recipe file | Overall bpw | Head bits | Expert distribution (14,336 pairs) | Text / with MTP footprint | WikiText-2 mean / median KLD |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| **Tier 1 v2** | [`recipes/recipe_tier1_v2_25floor.yaml`](./recipes/recipe_tier1_v2_25floor.yaml) | **3.1558** | 6 | 46 % at 2.5 · 16 % at 3.0 · 18 % at 3.5 · 20 % at 4.0 (none at 2.0) | 35.23 GiB / 36.51 GiB | **0.02747** / **0.01042** |
| **Tier 1** | [`recipes/recipe_tier1_tf.yaml`](./recipes/recipe_tier1_tf.yaml) | 3.0207 | 8 | 28 % at 2.0 · 18 % at 2.5 · 16 % at 3.0 · 18 % at 3.5 · 20 % at 4.0 | 33.95 GiB / 35.23 GiB | 0.03710 / 0.01272 |
| **Tier 2** | [`recipes/recipe_tier2_24g.yaml`](./recipes/recipe_tier2_24g.yaml) | 2.1833 | 6 | 86 % at 2.0 · 10 % at 2.5 · 4 % at 3.0 | 24.64 GiB / 25.55 GiB | 0.09320 / 0.04047 |

[`recipes/recipe_summary.json`](./recipes/recipe_summary.json) holds the exact bit-width counts and the size of each part. The footprints here come from that summary. The model card's comparison table measures the text weights slightly differently, so the chart above shows 35.31, 34.03 and 24.72 GiB.

## Rebuild the recipes without a GPU

You need Git and Python 3. No GPU, weights or extra packages are needed. The run takes a few seconds and writes about 5 MB.

```sh
git clone https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3.git
cd abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3
git checkout --detach 7c78ece3ef986a03373e48974c875e3fa1e924f5
python3 scripts/build_exl3_recipes.py \
  --public-counts data/public_expert_counts.tsv \
  --out-dir ./rebuilt-recipes
```

The folder `rebuilt-recipes` holds three YAML recipes and `recipe_summary.json`. The summary reports `"blend": "public-only"` and `achieved_bpw` values of 3.0207, 3.1558 and 2.1833, the same as the published recipes. [Check the source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/blob/7c78ece3ef986a03373e48974c875e3fa1e924f5/scripts/build_exl3_recipes.py#L395-L398)

The committed recipes blended two sets of routing counts with equal weight: the project's own decode and prompt counts, which are not in this repository, and the public multi-domain trace in [`data/public_expert_counts.tsv`](./data/public_expert_counts.tsv). A rebuild from the public counts alone keeps every total and every dense tensor. It moves some experts to a different bit width:

| Recipe | Expert pairs with a different bit width | Of |
| --- | ---: | ---: |
| Tier 1 v2 (3.16 bpw) | 5,633 | 14,336 |
| Tier 1 (3.02 bpw) | 7,319 | 14,336 |
| Tier 2 (2.18 bpw) | 1,866 | 14,336 |

So a public-only rebuild is a valid recipe of the same size. It is not the recipe behind the published files. To blend your own counts, pass them with `--bmain` and set the weight with `--public-weight`.

## What we learned

**Which experts are busy depends on the text.** The public trace (196,608 tokens) and the project's own counts rank the experts differently. The mean rank correlation over the 28 routed layers is 0.22, the lowest layer is 0.002 and the highest is 0.66. Only 37 % of the busiest quarter of experts is the same in both. That is why the recipes blend the two sources, and why a recipe tuned on one workload can starve another. [Router stability data](./data/router_stability.json)

**The recipe passed a gate against a uniform file before the full build.** Four blocks (3, 10, 22 and 33) and the output head were converted both ways and scored through all 40 layers against the unquantised reference.

| Mean KLD, lower is better | Per-expert recipe | Uniform (turboderp `sc_3.12bpw` allocation) | Change |
| --- | ---: | ---: | ---: |
| Held-out conversations (30,359 tokens) | 0.006927 | 0.007942 | −12.8 % |
| WikiText-2 (32,752 tokens) | 0.007310 | 0.008927 | −18.1 % |

The gate compares whole-model size: 3.0207 bpw for the recipe against 3.1169 bpw for the uniform allocation. Inside the four-block subset the recipe is larger (3.27 against 3.13 bpw), because its 8-bit output head weighs more in a small subset. Its experts are smaller (2.92 against 3.00 bpw). [Pilot output](./data/stage0_pilot_ab.json) · [Gate source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/blob/7c78ece3ef986a03373e48974c875e3fa1e924f5/scripts/stage0_gate.py#L1-L19)

**A 2.0 bpw floor was too low for the larger file.** Tier 1 put the coldest 28 % of experts at 2.0 bpw to pay for an 8-bit output head. Tier 1 v2 raises the floor to 2.5 bpw and uses a 6-bit head. The model card reports that this cut the worst 1 % of token divergence by about 30 %. Tier 2 keeps the 2.0 bpw floor. It is sized for 24 GB cards.

## Convert a model with a recipe

These steps come from the project's build. They need the unquantised weights, ExLlamaV3 and large NVIDIA GPUs. They were checked against the scripts for this review and were not run again.

1. Download the calibrated BF16 `s125` MTP overlay from Hugging Face (`abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO-cruc`, file `drafters/c4-mtp-d5-s125.safetensors`, SHA-256 `bf401d55587c730d04a89aadeac1d36f96f7ec5501fdc7395885f8bb63069132`) and the Stage 0 base weights (`mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`).
2. Attach the calibrated MTP head shard before quantisation:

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

4. Restore the lossless BF16 `s125` MTP overlay (`mtp-s125-bf16-overlay.safetensors` and the dual index) and normalise `config.json`:

```bash
python3 scripts/inject_calibrated_mtp.py restore-s125-bf16 \
  --exl3-dir ./out_tier1_v2 \
  --s125 ./c4-mtp-d5-s125.safetensors

python3 scripts/inject_calibrated_mtp.py fix-hf-config \
  --exl3-dir ./out_tier1_v2 \
  --bpw 3.1558
```

`scripts/run_tier1_v2.sh` and `scripts/run_stage0_and_convert.sh` hold the complete multi-GPU pipelines. The project ran them on four RTX PRO 6000 Blackwell cards with 96 GB each.

## The TensorFold patch

[`patches/tensorfold_nemochonk_exl3.patch`](./patches/tensorfold_nemochonk_exl3.patch) adds mixed-width EXL3 loading and the `s125` MTP kernels to [ashhart/TensorFold](https://github.com/ashhart/TensorFold). It changes 14 files.

TensorFold moves fast, so the patch needs a pinned commit. It applies to `324472fb` (2026-12-20). It does not apply to the upstream main branch as it stood on 2026-12-26 (`8940a575`).

Continue from the checkout above. The first line moves to its parent directory. You need Git and about 450 MB for one TensorFold snapshot. Nothing is built.

```sh
cd ..
mkdir TensorFold && git -C TensorFold init -q
git -C TensorFold fetch -q --depth 1 https://github.com/ashhart/TensorFold.git 324472fbd5eb5c140493b6a5072267a04631f783
git -C TensorFold checkout -q --detach FETCH_HEAD
git -C TensorFold apply --check "$PWD/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/patches/tensorfold_nemochonk_exl3.patch" && echo "patch applies"
```

The last line is `patch applies`. An error that names a file means the TensorFold commit is not the pinned one. [Check the source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/blob/7c78ece3ef986a03373e48974c875e3fa1e924f5/patches/tensorfold_nemochonk_exl3.patch)

`scripts/run_tier1_v2.sh` clones the newest TensorFold and then applies the patch. That step fails today. Check out `324472fbd5eb5c140493b6a5072267a04631f783` in `$WORK_DIR/TensorFold` before the script reaches it.

## What is in this repository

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

## Help, credits and licence

[Report a problem](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/issues) with the recipe file, the command, the commit of each tool and the full error. For a problem with running the files, use [euroKitty](https://github.com/abliter8-ai/euroKitty).

- **Scripts, recipes and documents in this repository:** the **MIT + NO CLAUDE License (`MITNC-1.0`)**. See [`LICENSE`](./LICENSE). Section 2 excludes named parties from the grant, so read it before you copy or redistribute this work.
- **Patches and upstream dependencies:** the patch targets [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`Apache-2.0`). [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) is `MIT`.
- **Weights:** derived weights remain under the **Mistral 5 Ecosystem Open-Weight Licence** (attribution: `2026 - Mistral`).
- **Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). The uniform comparison files are by turboderp.
- **Methods:** GSQ and RCO, cited above.

Reviewed 2026-12-26
