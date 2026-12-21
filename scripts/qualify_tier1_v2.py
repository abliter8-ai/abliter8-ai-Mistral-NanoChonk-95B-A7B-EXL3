#!/usr/bin/env python3
"""
IP-578 Follow-On: 4-GPU Parallel Qualification Suite for Tier 1 v2 (2.5 bpw floor + 6-bit lm_head).

Runs concurrently across all 4 GPUs:
  - GPU 0: `eval/qbench.py` on Held-Out In-Domain + Tool Calls (`eval_trace.json`)
           comparing HF-Base, Tier 1 v2 (3.16 bpw), Tier 1 (3.02 bpw), and turboderp sc_3.12bpw.
  - GPU 1: `eval/qbench.py` on Out-of-Domain WikiText-2 (`20 x 2048 = 40,960` tokens)
           comparing the exact same 4 models.
  - GPU 2: Patched TensorFold CUDA (`tf-nemochonk-cuda-check`) full-VRAM decode:
           `plain`, `Fused d=2, d=3, d=4` (`s125` BF16 MTP overlay, `exact=128/128`),
           and `DFlash2 B=16` using `abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw`.
  - GPU 3: ExLlamaV3 15-scenario functional suite (`temp=1.0, top_p=1.0, min_p=0.005`),
           10-problem unit-tested Python coding suite, and ExLlamaV3 `s125` MTP & 8-bit `DFlash2` parity.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run_logged(cmd: list[str], env: dict[str, str], log_file: Path, label: str) -> None:
    t0 = time.time()
    print(f"[START] {label} -> {log_file.name}", flush=True)
    with log_file.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        rc = p.wait()
    dt = time.time() - t0
    print(f"[DONE]  {label}: rc={rc} in {dt:.1f}s", flush=True)
    if rc != 0:
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(f"{label} failed (rc={rc}) after {dt:.1f}s:\n{tail}")


def build_qbench_yamls(w: Path, results_dir: Path) -> tuple[Path, Path]:
    import yaml

    cache_dir = w / "qbench_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    models = [
        {"label": "HF-Base (MXFP4/BF16)", "group": "reference", "engine": "exllamav3", "source": str(w / "hf-base")},
        {"label": "IP-578 Tier 1 v2 (3.16 bpw)", "group": "IP-578", "engine": "exllamav3", "source": str(w / "out_tier1_v2")},
        {"label": "IP-578 Tier 1 (3.02 bpw)", "group": "IP-578", "engine": "exllamav3", "source": str(w / "controls" / "tier1_3.02bpw")},
        {"label": "turboderp sc_3.12bpw", "group": "turboderp", "engine": "exllamav3", "source": str(w / "controls" / "sc_3.12bpw")},
    ]

    p_in = results_dir / "qbench_t1v2_indomain.yaml"
    p_in.write_text(yaml.safe_dump({
        "title": "NemoChonk-Nano-95B-A7B — Tier 1 v2 Held-Out In-Domain + Tool Calls",
        "reference_quant": "mxfp4",
        "test_trace": str(w / "traces" / "eval_trace.json"),
        "logit_cache": {"dir": str(cache_dir / "indomain"), "max_size_gb": 90},
        "models": models,
        "output": {"results": str(results_dir / "qbench_t1v2_indomain.json")},
    }, sort_keys=False))

    p_w2 = results_dir / "qbench_t1v2_wiki2.yaml"
    p_w2.write_text(yaml.safe_dump({
        "title": "NemoChonk-Nano-95B-A7B — Tier 1 v2 Out-of-Domain WikiText-2",
        "reference_quant": "mxfp4",
        "test_data": {"source": "wiki2", "rows": 20, "length": 2048, "stride": 2048},
        "tokenizer": {"source": str(w / "hf-base"), "template": False},
        "logit_cache": {"dir": str(cache_dir / "wiki2"), "max_size_gb": 90},
        "models": models,
        "output": {"results": str(results_dir / "qbench_t1v2_wiki2.json")},
    }, sort_keys=False))

    return p_in, p_w2


def lane_gpu0_qbench_indomain(w: Path, results_dir: Path, p_in: Path) -> None:
    out_json = results_dir / "qbench_t1v2_indomain.json"
    if out_json.exists():
        print(f"[SKIP] {out_json.name} already exists.", flush=True)
        return
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"}
    run_logged(
        [sys.executable, "-u", str(w / "exllamav3" / "eval" / "qbench.py"), str(p_in)],
        env,
        results_dir / "qbench_t1v2_indomain.log",
        "GPU0 qbench_indomain",
    )


def lane_gpu1_qbench_wiki2(w: Path, results_dir: Path, p_w2: Path) -> None:
    out_json = results_dir / "qbench_t1v2_wiki2.json"
    if out_json.exists():
        print(f"[SKIP] {out_json.name} already exists.", flush=True)
        return
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "PYTHONUNBUFFERED": "1"}
    run_logged(
        [sys.executable, "-u", str(w / "exllamav3" / "eval" / "qbench.py"), str(p_w2)],
        env,
        results_dir / "qbench_t1v2_wiki2.log",
        "GPU1 qbench_wiki2",
    )


def lane_gpu2_tensorfold_cuda(w: Path, results_dir: Path) -> None:
    tf_bin = w / "TensorFold" / "zig-out" / "bin" / "tf-nemochonk-cuda-check"
    assert tf_bin.exists(), f"Missing {tf_bin}"
    df_dir = w / "dflash2_8b"
    assert df_dir.exists(), f"Missing 8-bit EXL3 DFlash2 at {df_dir}"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "2"}

    cases = [
        ("tf_tier1_v2_full", w / "out_tier1_v2"),
        ("tf_tier1_302_dflash8b", w / "controls" / "tier1_3.02bpw"),
        ("tf_turboderp_312_dflash8b", w / "controls" / "sc_3.12bpw"),
    ]
    for name, mdir in cases:
        log_f = results_dir / f"{name}.log"
        if log_f.exists() and "[tools] DFlash2 B=16" in log_f.read_text(errors="replace"):
            print(f"[SKIP] {log_f.name} already complete.", flush=True)
            continue
        run_logged([str(tf_bin), str(mdir), "-", "128", str(df_dir)], env, log_f, f"GPU2 {name}")


def lane_gpu3_functional_and_exl3(w: Path, results_dir: Path) -> None:
    qual_script = w / "scripts" / "run_qualification.py"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "3", "PYTHONUNBUFFERED": "1"}

    jobs = [
        {
            "label": "tier1_v2_plain",
            "model_dir": str(w / "out_tier1_v2"),
            "use_mtp": False,
            "draft_dir": None,
            "gpu_split": "90",
            "moe_cpu_split": 0,
            "draft_moe_cpu_split": 0,
            "run_functional_15": False,
            "run_concurrency": False,
        },
        {
            "label": "tier1_v2_mtp_s125_bf16",
            "model_dir": str(w / "out_tier1_v2"),
            "use_mtp": True,
            "draft_dir": None,
            "gpu_split": "90",
            "moe_cpu_split": 0,
            "draft_moe_cpu_split": 0,
            "run_functional_15": True,
            "run_concurrency": False,
        },
        {
            "label": "tier1_v2_dflash2_8bit",
            "model_dir": str(w / "out_tier1_v2"),
            "use_mtp": False,
            "draft_dir": str(w / "dflash2_8b"),
            "gpu_split": "90",
            "moe_cpu_split": 0,
            "draft_moe_cpu_split": 0,
            "run_functional_15": False,
            "run_concurrency": False,
        },
    ]

    for jb in jobs:
        lbl = jb["label"]
        out_f = results_dir / f"_exl3_{lbl}.json"
        if out_f.exists():
            print(f"[SKIP] {out_f.name} already exists.", flush=True)
            continue
        spec = {"workspace": str(w), **jb, "out_file": str(out_f)}
        run_logged(
            [sys.executable, "-u", str(qual_script), "--mode", "worker", "--worker-spec", json.dumps(spec)],
            env,
            results_dir / f"exl3_{lbl}.log",
            f"GPU3 {lbl}",
        )

    p_plain = json.loads((results_dir / "_exl3_tier1_v2_plain.json").read_text())
    for cand in ("tier1_v2_mtp_s125_bf16", "tier1_v2_dflash2_8bit"):
        f_cand = results_dir / f"_exl3_{cand}.json"
        d_cand = json.loads(f_cand.read_text())
        for pi in range(len(p_plain["prompts"])):
            d_cand["prompts"][pi]["greedy_exact_vs_plain"] = (
                p_plain["prompts"][pi]["first_64_ids"] == d_cand["prompts"][pi]["first_64_ids"]
            )
        f_cand.write_text(json.dumps(d_cand, indent=2))


def summarize_results(results_dir: Path) -> None:
    summary = {}
    for suite in ("indomain", "wiki2"):
        f = results_dir / f"qbench_t1v2_{suite}.json"
        if f.exists():
            rows = json.loads(f.read_text())
            parsed = []
            for r in rows:
                hi_bucket = next((b for b in r.get("kld_buckets", []) if b.get("conf_range") == [0.95, 1.0]), None)
                parsed.append({
                    "label": r["label"],
                    "bpw_layer": r.get("bpw_layer"),
                    "bpw_head": r.get("bpw_head"),
                    "vram_gb": round(r.get("vram_gb", 0.0), 3),
                    "ppl": round(r.get("ppl", 0.0), 5),
                    "kld_median": r.get("kld_median"),
                    "kld_mean": r.get("kld"),
                    "kld_p90": r.get("kld_p90"),
                    "kld_p99": r.get("kld_p99"),
                    "conf_095_100_mean": hi_bucket["mean"] if hi_bucket else None,
                    "conf_095_100_median": hi_bucket["median"] if hi_bucket else None,
                })
            summary[f"qbench_{suite}"] = parsed

    f_func = results_dir / "_exl3_tier1_v2_mtp_s125_bf16.json"
    if f_func.exists():
        df = json.loads(f_func.read_text())
        summary["functional_15"] = {
            "passed": df["functional_15"]["passed"],
            "total": df["functional_15"]["total"],
        }
        summary["code_bench_10"] = {
            "passed": df["code_bench_10"]["passed"],
            "total": df["code_bench_10"]["total"],
        }
        summary["exl3_mtp_vram_loaded_gib"] = df["vram_loaded_gib"]
        summary["exl3_mtp_mean_tok_per_round"] = df["mean_tok_per_round"]

    (results_dir / "tier1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== TIER 1 V2 QUALIFICATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path("./work"))
    args = ap.parse_args()

    w = args.workspace
    res_dir = w / "results_t1v2"
    res_dir.mkdir(parents=True, exist_ok=True)
    p_in, p_w2 = build_qbench_yamls(w, res_dir)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(lane_gpu0_qbench_indomain, w, res_dir, p_in),
            pool.submit(lane_gpu1_qbench_wiki2, w, res_dir, p_w2),
            pool.submit(lane_gpu2_tensorfold_cuda, w, res_dir),
            pool.submit(lane_gpu3_functional_and_exl3, w, res_dir),
        ]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    summarize_results(res_dir)


if __name__ == "__main__":
    main()
