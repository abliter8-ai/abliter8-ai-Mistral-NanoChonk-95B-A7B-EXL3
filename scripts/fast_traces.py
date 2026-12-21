#!/usr/bin/env python3
"""
IP-578 Fast Data-Parallel 8-GPU Trace Generator.

ExLlamaV3's autoregressive `Generator` on unquantized MoE checkpoints (`hf-base`) lacks a fused
grouped-GEMM kernel (`self.is_quantized == False`), falling back to 512 per-expert Python matmuls
per layer (~3.3 tok/s). Per `sc_trace.py` and `doc/optimize.md`, we sample the public calibration
and held-out evaluation token-ID streams using the high-bitrate 4.12-bpw EXL3 checkpoint
(`turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` @ `sc_4.12bpw`, fitting on a single 96 GB GPU
with fused EXL3 grouped MoE kernels), sharded across all 8 GPUs:
  - GPUs 0..6 (7 shards): `sc_trace` (`CONVERSATIONS[rank::7]`, 2 epochs, ~630K+ tokens -> 256 x 2048)
  - GPU 7: `eval/qbench_prompts.py` (`general,tools` x `en,zh,fr`, 30% tool calls, >=36,000 resp tokens)

All downstream router profiling (`stage0_gate.py router-profile`), pilot quantization (`pilot-ab`),
full Tier 1 & Tier 2 conversions (`convert.py`), and `qbench.py` reference scoring still run directly
against the unquantized `hf-base` weights and reference logits.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path


def run_worker_sc_trace(exl3_dir: Path, model_dir: Path, out_json: Path, rank: int, num_shards: int, target_tokens: int) -> subprocess.Popen:
    code = f"""
import argparse, json, sys
sys.path.insert(0, {str(exl3_dir)!r})
import sc_trace
from exllamav3 import model_init
from eval.api_source import add_api_args

sc_trace.CONVERSATIONS = sc_trace.CONVERSATIONS[{rank}::{num_shards}]
parser = argparse.ArgumentParser(allow_abbrev=False)
model_init.add_args(parser, default_cache_size=131072, add_draft_model_args=True, default_autosplit_max_batch_size=32)
parser.add_argument("-o", "--output", type=str, required=True)
parser.add_argument("-co", "--cal_out", type=str, default=None)
parser.add_argument("-cr", "--cal_rows", type=int, default=250)
parser.add_argument("-cc", "--cal_cols", type=int, default=2048)
parser.add_argument("--target_tokens", type=int, default=None)
parser.add_argument("--max_new_tokens", type=int, default=3072)
parser.add_argument("--max_epochs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("-tv", "--template_vars", type=json.loads, default={{}})
add_api_args(parser)

args = parser.parse_args([
    "-m", {str(model_dir)!r},
    "-o", {str(out_json)!r},
    "-co", {str(out_json.with_suffix('.safetensors'))!r},
    "-cs", "65536",
    "-cr", "128",
    "-cc", "2048",
    "--target_tokens", "{target_tokens}",
    "--max_new_tokens", "2048",
    "--max_epochs", "2",
    "--seed", "{rank}",
    "-ambs", "32",
])
sc_trace.main(args)
"""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(rank)
    env["PYTHONUNBUFFERED"] = "1"
    log_path = out_json.with_suffix(".log")
    log_f = open(log_path, "w")
    return subprocess.Popen([sys.executable, "-u", "-c", code], env=env, stdout=log_f, stderr=subprocess.STDOUT)


def run_worker_eval_trace(exl3_dir: Path, model_dir: Path, out_json: Path, gpu_id: int, min_tokens: int, log_path: Path) -> subprocess.Popen:
    cmd = [
        sys.executable, "-u", str(exl3_dir / "eval" / "qbench_prompts.py"),
        "-m", str(model_dir),
        "-o", str(out_json),
        "-cs", "65536",
        "--domain", "general,tools",
        "--lang", "en,zh,fr",
        "--tool_frac", "0.30",
        "--min_tokens", str(min_tokens),
        "--max_new_tokens", "2048",
        "-ambs", "32",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    log_f = open(log_path, "w")
    return subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exllamav3-dir", type=Path, required=True)
    ap.add_argument("--sampler-model", type=Path, required=True)
    ap.add_argument("--traces-dir", type=Path, required=True)
    ap.add_argument("--logs-dir", type=Path, required=True)
    ap.add_argument("--cal-rows", type=int, default=256)
    ap.add_argument("--cal-cols", type=int, default=2048)
    ap.add_argument("--eval-min-tokens", type=int, default=36000)
    ap.add_argument("--num-gpus", type=int, default=0, help="Total GPUs to use (0 = auto-detect via torch.cuda.device_count())")
    args = ap.parse_args()

    if args.num_gpus <= 0:
        import torch
        total_gpus = torch.cuda.device_count()
    else:
        total_gpus = args.num_gpus
    assert total_gpus >= 2, f"fast_traces.py requires >= 2 GPUs, found {total_gpus}"
    num_cal_shards = total_gpus - 1
    eval_gpu = total_gpus - 1
    per_shard_target = max(95000, (665000 + num_cal_shards - 1) // num_cal_shards)

    args.traces_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = args.traces_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    idx_file = args.sampler_model / "model.safetensors.index.json"
    need_dl = not idx_file.exists()
    if not need_dl:
        wmap = json.loads(idx_file.read_text()).get("weight_map", {})
        need_dl = not wmap or any(not (args.sampler_model / fn).exists() for fn in set(wmap.values()))
    if need_dl:
        print(f"Downloading turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 @ sc_4.12bpw -> {args.sampler_model}...", flush=True)
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3",
            revision="sc_4.12bpw",
            local_dir=str(args.sampler_model),
        )

    cal_st = args.traces_dir / "cal_trace.safetensors"
    cal_json = args.traces_dir / "cal_trace.json"
    eval_json = args.traces_dir / "eval_trace.json"

    procs: list[tuple[str, subprocess.Popen]] = []

    if not cal_st.exists():
        for rank in range(num_cal_shards):
            shard_json = shards_dir / f"cal_shard_{rank}.json"
            if shard_json.exists():
                continue
            print(f"Launching sc_trace shard {rank}/{num_cal_shards} (target={per_shard_target}) on GPU {rank}...", flush=True)
            procs.append((f"cal_shard_{rank}", run_worker_sc_trace(
                args.exllamav3_dir, args.sampler_model, shard_json, rank, num_cal_shards, per_shard_target
            )))

    if not eval_json.exists():
        print(f"Launching eval_trace (qbench_prompts) on GPU {eval_gpu}...", flush=True)
        procs.append(("eval_trace", run_worker_eval_trace(
            args.exllamav3_dir, args.sampler_model, eval_json, eval_gpu, args.eval_min_tokens, args.logs_dir / "eval_trace.log"
        )))

    t0 = time.time()
    while True:
        alive = [name for name, p in procs if p.poll() is None]
        if not alive:
            break
        elapsed = int(time.time() - t0)
        print(f"  [{elapsed:4d}s] running workers ({len(alive)}/{len(procs)}): {', '.join(alive)}", flush=True)
        time.sleep(15)

    failed = [(name, p.returncode) for name, p in procs if p.returncode != 0]
    if failed:
        for name, rc in failed:
            print(f"ERROR: worker {name} exited with code {rc}", flush=True)
        sys.exit(1)

    if not cal_st.exists():
        import torch
        from safetensors.torch import save_file

        merged_rows = []
        total_in = total_out = 0
        vocab_size = None
        template_vars = {}
        for rank in range(num_cal_shards):
            d = json.loads((shards_dir / f"cal_shard_{rank}.json").read_text())
            vocab_size = d.get("vocab_size", vocab_size)
            template_vars = d.get("template_vars", template_vars)
            for row in d["rows"]:
                row = dict(row)
                row["conversation"] = row["conversation"] * num_cal_shards + rank
                merged_rows.append(row)
                total_in += len(row["input_ids"])
                total_out += len(row["response_ids"])

        out = {
            "model": str(args.sampler_model),
            "vocab_size": vocab_size,
            "template_vars": template_vars,
            "meta": {"rows": len(merged_rows), "input_tokens": total_in, "output_tokens": total_out},
            "rows": merged_rows,
        }
        cal_json.write_text(json.dumps(out))

        # Pack cal_rows x cal_cols preferring substantial rows first (>=512 tokens), shuffled deterministically
        order = list(range(len(merged_rows)))
        random.Random(0).shuffle(order)
        long_rows = [i for i in order if len(merged_rows[i]["input_ids"]) + len(merged_rows[i]["response_ids"]) >= 512]
        short_rows = [i for i in order if len(merged_rows[i]["input_ids"]) + len(merged_rows[i]["response_ids"]) < 512]
        chosen = (long_rows + short_rows)[: args.cal_rows]
        random.Random(42).shuffle(chosen)

        n_rows = len(chosen)
        packed = torch.zeros((n_rows, args.cal_cols), dtype=torch.long)
        lengths = torch.zeros((n_rows,), dtype=torch.long)
        for r, idx in enumerate(chosen):
            ids = (merged_rows[idx]["input_ids"] + merged_rows[idx]["response_ids"])[: args.cal_cols]
            packed[r, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths[r] = len(ids)
        save_file({"input_ids": packed, "lengths": lengths}, str(cal_st))
        print(
            f"Merged {len(merged_rows)} rows ({total_in:,} in + {total_out:,} out tokens) -> "
            f"packed {n_rows} x {args.cal_cols} (mean len {lengths.float().mean():.0f}, "
            f"total packed {int(lengths.sum()):,}) into {cal_st}",
            flush=True,
        )


if __name__ == "__main__":
    main()
