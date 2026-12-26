# Working on NemoChonk Nano EXL3 recipes

Read [the README](./README.md) and [the project record](./docs/abliter8/repo.json). The evidence applies to revision 7c78ece3ef986a03373e48974c875e3fa1e924f5. Check the current revision and the working tree before you edit.

Read [LICENSE](./LICENSE) before you copy, adapt or redistribute anything from this repository. Section 2 excludes named parties from the grant.

## What this repository holds

Three EXL3 recipes for NemoChonk Nano 95B, the generator that writes them, the routing counts and gate results behind them, the multi-GPU build scripts and one TensorFold patch. It holds no weights.

## Verify the baseline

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

Continue from the checkout above. The first line moves to its parent directory. You need Git and about 450 MB for one TensorFold snapshot. Nothing is built.

```sh
cd ..
mkdir TensorFold && git -C TensorFold init -q
git -C TensorFold fetch -q --depth 1 https://github.com/ashhart/TensorFold.git 324472fbd5eb5c140493b6a5072267a04631f783
git -C TensorFold checkout -q --detach FETCH_HEAD
git -C TensorFold apply --check "$PWD/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/patches/tensorfold_nemochonk_exl3.patch" && echo "patch applies"
```

The last line is `patch applies`. An error that names a file means the TensorFold commit is not the pinned one. [Check the source](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-EXL3/blob/7c78ece3ef986a03373e48974c875e3fa1e924f5/patches/tensorfold_nemochonk_exl3.patch)

## Rules for the recipes

- The YAML files in `recipes/` are generated. Change `scripts/build_exl3_recipes.py` or its inputs and run it again. Do not edit a recipe by hand.
- The files in `recipes/` are the ones behind the published weights. They used private routing counts as well as the public ones. Write a rebuild to a new folder and never overwrite them with a public-only rebuild.
- Keep the generator's limits: routed experts from 2.0 to 4.0 bpw, dense trunk projections at 4 bpw or more, only rates that ExLlamaV3 `mul1` accepts, `w1` and `w2` tied per expert, and the mixer Q/K/V/O-gate projections tied.
- Expert use depends on the kind of text. Before you tune a recipe for a workload, collect routing counts on that workload and blend them. Do not assume that the public trace describes it.

## Rules for the evidence

- Compare files only when they were scored in the same pass: the same reference weights, tokeniser, inputs and aggregation.
- Report the median, the mean and the tail together. The per-expert recipe wins the median and loses the worst 1 % of tokens to the uniform file.
- Keep the raw reference logits of any new scoring run with the hash of the inputs, so later files can be compared with the same reference.
- A low divergence is not a task result. Run the functional checks in `scripts/run_qualification.py` or your own tasks before you claim quality.

## Rules for the build scripts and the patch

- The patch applies to TensorFold at `324472fbd5eb5c140493b6a5072267a04631f783`. `scripts/run_tier1_v2.sh` clones the newest TensorFold, where the patch fails. Pin the commit, or rebase the patch and record the new commit in the README and the project record.
- The build scripts install packages, download weights and use every GPU on the host. Read a script fully before you run it, and run it only on a machine set aside for the build.
- Do not add raw model output, host names, addresses or private paths.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Report the result

Give the commands you ran, the commit of this repository, ExLlamaV3 and TensorFold, the recipe file, what you observed and what you skipped. Separate file size, divergence, task results and speed. If a change costs output quality, state the gain and the loss and let the user decide.

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**
