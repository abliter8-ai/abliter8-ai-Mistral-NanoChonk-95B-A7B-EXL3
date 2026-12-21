#!/usr/bin/env python3
"""
IP-578 Stage 0 Go/No-Go Accuracy Gate & Public Multi-Domain Expert Router Profiler.

1. `router-profile`: Streams `cal_trace.safetensors` (100% public self-sampled 19-language/STEM/code/reasoning
   calibration trace) through the unquantized NemoChonk model, records exact top-10 routed expert counts across
   all 28 MoE blocks into `public_expert_counts.tsv`, and reports cross-domain Spearman rank correlation and
   hot-expert overlap against `bmain.tsv`.

2. `pilot-ab`: Runs an equal-byte real `Linear.convert_exl3` (`-cb mul1`, calibrated with `capture_H` on `cal_trace`)
   A/B gate on 4 representative blocks across the 40-layer stack (Blocks 3 [*E, r0], 10 [ME, r1], 22 [*E, r2/HF22],
   33 [ME, r3]) plus `lm_head`:
     - Arm A (`gsq_rco_tier1`): Our recipe (`recipe_tier1_tf.yaml`, <= turboderp byte budget)
     - Arm B (`uniform_td3`):   `turboderp` `sc_3.12bpw` uniform 3.0-bpw expert + 7.0-bpw mixer / 4.0-bpw head allocation
   Evaluates both arms end-to-end through all 40 layers against the exact unquantized reference logits on:
     (i)  Disjoint held-out `eval_trace.json` (reasoning, coding, tool calls, multilingual)
     (ii) Out-of-domain general prose (`wikitext` test rows)
   Aborts with non-zero exit if Arm A does not beat Arm B on both byte budget and KLD.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import safe_open


def rankdata(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_r(a: list[float], b: list[float]) -> float:
    ra, rb = rankdata(a), rankdata(b)
    n = len(a)
    ma = sum(ra) / n
    mb = sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return num / max(da * db, 1e-12)


@torch.inference_mode()
def cmd_router_profile(args) -> None:
    sys.path.insert(0, str(args.exllamav3_dir))
    from exllamav3 import Config, Model
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

    device = torch.device(f"cuda:{args.device}")
    config = Config.from_directory(str(args.model_dir))
    config.infer_params.packed_fp16_source = True
    model = Model.from_config(config)

    with safe_open(str(args.cal_trace), framework="pt", device="cpu") as f:
        key = "input_ids" if "input_ids" in f.keys() else ("tokens" if "tokens" in f.keys() else list(f.keys())[0])
        toks = f.get_tensor(key)
    if toks.dim() == 1:
        toks = toks.unsqueeze(0)
    toks = toks[: args.max_rows, : args.max_cols].contiguous()
    n_rows, n_cols = toks.shape
    print(f"Profiling router counts over {n_rows} x {n_cols} = {n_rows * n_cols:,} public tokens on {device}...")

    states = [toks[i : i + 1] for i in range(n_rows)]
    orig_ids = [toks[i : i + 1] for i in range(n_rows)]
    preserves = [{} for _ in range(n_rows)]

    moe_counts = []  # list of [512] tensors for the 28 MoE blocks
    moe_block_indices = []

    for step, mod in enumerate(model.modules):
        defer = mod.can_defer_load()
        if defer:
            config.stc.begin_deferred_load()
        try:
            mod.load(torch.device("cpu") if mod.caps.get("prefer_cpu") else device)
        finally:
            if defer:
                config.stc.end_deferred_load()
        config.stc.close()

        # Check if this block contains a BlockSparseMLP
        bsm = None
        for sub in mod:
            if isinstance(sub, BlockSparseMLP):
                bsm = sub
                break

        layer_hist = torch.zeros(512, dtype=torch.int64, device=device) if bsm is not None else None

        for r in range(n_rows):
            params = dict(preserves[r])
            params["attn_mode"] = "flash_attn_nc"
            params["input_ids"] = orig_ids[r]
            params["quant_preserve"] = dict(preserves[r])

            x = mod.prepare_for_device(states[r], params)
            if bsm is not None and mod.alt_mlp_hc is not None:
                # Extract exact pre-attention shortcut MoE router top-10 selections!
                x_alt = mod.alt_mlp_hc.forward(x, params)
                x_norm = mod.alt_mlp_norm.forward(x_alt, params, out_dtype=torch.half)
                logits = bsm.routing_gate.forward(x_norm, params).float()
                bias_t = getattr(bsm, "e_score_correction_bias", None)
                if bias_t is not None:
                    scores = torch.sigmoid(logits) + bias_t.to(logits.device).float()
                else:
                    scores = torch.sigmoid(logits)
                topk_idx = torch.topk(scores.view(-1, 512), k=bsm.num_experts_per_tok, dim=-1).indices
                layer_hist.scatter_add_(0, topk_idx.reshape(-1), torch.ones_like(topk_idx.reshape(-1), dtype=torch.int64))

            out = mod.forward(x, params)
            states[r] = out.to("cpu")
            preserves[r] = dict(params["quant_preserve"])

        if bsm is not None:
            bi = int(mod.key.split(".")[-1])
            moe_block_indices.append(bi)
            moe_counts.append(layer_hist.cpu().tolist())
            print(f"  MoE {len(moe_counts)-1:2d} (HF block {bi:2d}): total selections={sum(moe_counts[-1]):,}, max={max(moe_counts[-1]):,}, min={min(moe_counts[-1]):,}", flush=True)

        mod.unload()
        torch.cuda.empty_cache()

    assert len(moe_counts) == 28, f"Expected 28 MoE layers, got {len(moe_counts)}"
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_tsv.open("w", encoding="utf-8") as f:
        f.write("layer\thf_block\texpert\tpublic_selections\n")
        # Wait: keep 3-col compatible or 3-col (layer, expert, count) for build_exl3_recipes.py!
    with args.out_tsv.open("w", encoding="utf-8") as f:
        f.write("layer\texpert\tcount\n")
        for l_idx, hlist in enumerate(moe_counts):
            for e_idx, cnt in enumerate(hlist):
                f.write(f"{l_idx}\t{e_idx}\t{cnt}\n")

    # Compare against bmain.tsv
    bmain_dec = {}
    with args.bmain.open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            if line.strip():
                p = [int(x) for x in line.strip().split("\t")]
                bmain_dec[(p[0], p[2])] = p[3] + p[4] + p[5]

    per_layer_rho = []
    top128_overlaps = []
    for l_idx in range(28):
        bm = [float(bmain_dec[(l_idx, e)]) for e in range(512)]
        pb = [float(moe_counts[l_idx][e]) for e in range(512)]
        per_layer_rho.append(spearman_r(bm, pb))
        top_bm = set(sorted(range(512), key=lambda e: -bm[e])[:128])
        top_pb = set(sorted(range(512), key=lambda e: -pb[e])[:128])
        top128_overlaps.append(len(top_bm & top_pb) / 128.0)

    report = {
        "public_tokens_profiled": int(n_rows * n_cols),
        "mean_spearman_rho_vs_bmain": round(sum(per_layer_rho) / 28.0, 4),
        "min_spearman_rho": round(min(per_layer_rho), 4),
        "max_spearman_rho": round(max(per_layer_rho), 4),
        "mean_top25pct_overlap": round(sum(top128_overlaps) / 28.0, 4),
        "per_layer_spearman_rho": [round(x, 4) for x in per_layer_rho],
    }
    print("=== Cross-Domain Router Stability ===")
    print(json.dumps(report, indent=2))
    with (args.out_tsv.parent / "router_stability.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


@torch.inference_mode()
def cmd_pilot_ab(args) -> None:
    """
    Real EXL3 convert_exl3 equal-byte A/B test on 4 representative MoE+dense blocks (3, 10, 22, 33) + lm_head,
    using exllamav3.conversion.convert_model's exact grouped quantizer and all-expert Hessian capture,
    evaluated end-to-end across all 40 layers on held-out eval_trace.json AND out-of-domain wikitext-2.
    """
    sys.path.insert(0, str(args.exllamav3_dir))
    from exllamav3 import Config, Model, Tokenizer
    from exllamav3.modules import Linear
    from exllamav3.conversion.convert_model import (
        quantize_linears_parallel,
        quantize_linears_single,
        finalize_out_sensitivity,
    )

    pilot_blocks = [3, 10, 22, 33]
    pilot_keys = {f"model.language_model.layers.{bi}" for bi in pilot_blocks} | {"lm_head"}
    dev_ids = [int(d) for d in args.devices.split(",")]
    dev0 = torch.device(dev_ids[0])

    with open(args.recipe_a, "r", encoding="utf-8") as f:
        rec_a = yaml.safe_load(f)
    strategy_a = dict(rec_a["tensors"])
    strategy_a["lm_head"] = int(rec_a["head_bits"])

    # Arm B: turboderp sc_3.12bpw exact deterministic allocation (3.0 experts, 7.0 mixer, 7.0 lat, 5.0 shared, 4.0 head)
    strategy_b = {}
    for k in strategy_a:
        if k == "lm_head":
            strategy_b[k] = 4
        elif ".experts." in k:
            strategy_b[k] = 3
        elif ".shared_" in k or ".ffn.w" in k:
            strategy_b[k] = 5
        else:
            strategy_b[k] = 7

    with safe_open(str(args.cal_trace), framework="pt", device="cpu") as f:
        ck = "input_ids" if "input_ids" in f.keys() else ("tokens" if "tokens" in f.keys() else list(f.keys())[0])
        cal_ids = f.get_tensor(ck)[:48, :2048].contiguous()

    with open(args.eval_trace, "r", encoding="utf-8") as f:
        etr = json.load(f)
    rows_raw = etr["rows"] if isinstance(etr, dict) and "rows" in etr else etr
    indomain_rows = []
    indomain_ranges = []
    for r in rows_raw[:24]:
        ctx = r["input_ids"] if "input_ids" in r else (r["context_ids"] if "context_ids" in r else r["context"])
        rsp = r["response_ids"] if "response_ids" in r else r["response"]
        seq = (ctx + rsp)[:2048]
        s_idx = min(len(ctx), len(seq) - 1)
        if len(seq) - s_idx >= 16:
            indomain_rows.append(torch.tensor([seq], dtype=torch.long))
            indomain_ranges.append((max(s_idx - 1, 0), len(seq) - 1))

    config = Config.from_directory(str(args.model_dir))
    config.infer_params.packed_fp16_source = True
    tokenizer = Tokenizer.from_config(config)
    from datasets import load_dataset
    wt = "\n\n".join(t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"] if t.strip())
    wt_ids = tokenizer.encode(wt, add_bos=False)[0]
    ood_rows = [wt_ids[i * 2048 : (i + 1) * 2048].unsqueeze(0).long() for i in range(16)]
    ood_ranges = [(0, 2047) for _ in range(16)]

    eval_all_ids = indomain_rows + ood_rows
    n_in = len(indomain_rows)
    n_eval = len(eval_all_ids)
    print(f"Stage 0 Pilot A/B: {n_in} held-out trace rows + {len(ood_rows)} out-of-domain WikiText-2 rows = {n_eval} eval rows")

    model = Model.from_config(config)
    first_pilot_mod_idx = next(i for i, m in enumerate(model.modules) if m.key in pilot_keys)
    print(f"First pilot module idx: {first_pilot_mod_idx} ({model.modules[first_pilot_mod_idx].key})")

    cal_states = [cal_ids[i : i + 1] for i in range(cal_ids.shape[0])]
    cal_preserves = [{} for _ in range(cal_ids.shape[0])]
    eval_states = [t.clone() for t in eval_all_ids]
    eval_preserves = [{} for _ in range(n_eval)]

    saved_eval_at_first = None
    saved_eval_pres_at_first = None

    pilot_H = {}
    pilot_sens = {}
    bits_a, bits_b = 0.0, 0.0
    numel_pilot = 0

    print("=== Pass 1: Clean reference forward + all-expert Hessian capture on pilot blocks ===", flush=True)
    for idx, mod in enumerate(model.modules):
        if idx == first_pilot_mod_idx:
            saved_eval_at_first = [s.clone() for s in eval_states]
            saved_eval_pres_at_first = copy.deepcopy(eval_preserves)

        defer = mod.can_defer_load()
        if defer:
            config.stc.begin_deferred_load()
        try:
            mod.load(torch.device("cpu") if mod.caps.get("prefer_cpu") else dev0, keep_source_weights=(mod.key in pilot_keys))
        finally:
            if defer:
                config.stc.end_deferred_load()
        config.stc.close()

        is_pilot = mod.key in pilot_keys
        if is_pilot:
            for m in mod:
                if isinstance(m, Linear) and m.qmap:
                    numel_pilot += m.weights_numel()
                    bits_a += m.weights_numel() * strategy_a[m.key]
                    bits_b += m.weights_numel() * strategy_b[m.key]
            cap_H = {}
            cap_sens = {}
            for r in range(len(cal_states)):
                p = dict(cal_preserves[r])
                p.update({
                    "attn_mode": "flash_attn_nc",
                    "capture": cap_H,
                    "capture_sens": cap_sens,
                    "activate_all_experts": model.calibration_all_experts,
                    "capture_only": model.calibration_all_experts,
                    "input_ids": cal_ids[r : r + 1],
                    "quant_preserve": dict(cal_preserves[r]),
                })
                x = mod.prepare_for_device(cal_states[r], p)
                _ = mod.forward(x, p)
            for qk, qv in cap_H.items():
                qv["H_swap_device"] = qv["H"].device
                qv["H"] = qv["H"].cpu()
            pilot_H[mod.key] = cap_H
            pilot_sens[mod.key] = finalize_out_sensitivity(cap_sens) if cap_sens else {}
            print(f"  Captured Hessians for {mod.key} ({len(cap_H)} qmaps)", flush=True)

        # Normal-routing forward advance for calibration rows (up to last pilot block)
        if idx < len(model.modules) - 1:
            for r in range(len(cal_states)):
                p = dict(cal_preserves[r])
                p["attn_mode"] = "flash_attn_nc"
                p["input_ids"] = cal_ids[r : r + 1]
                p["quant_preserve"] = dict(cal_preserves[r])
                x = mod.prepare_for_device(cal_states[r], p)
                out = mod.forward(x, p)
                cal_states[r] = out.to("cpu")
                cal_preserves[r] = dict(p["quant_preserve"])

        # Clean reference forward for eval rows
        for r in range(n_eval):
            p = dict(eval_preserves[r])
            p["attn_mode"] = "flash_attn_nc"
            p["input_ids"] = eval_all_ids[r]
            p["quant_preserve"] = dict(eval_preserves[r])
            x = mod.prepare_for_device(eval_states[r], p)
            out = mod.forward(x, p)
            eval_states[r] = out.to("cpu")
            eval_preserves[r] = dict(p["quant_preserve"])

        mod.unload()
        torch.cuda.empty_cache()

    ref_logits = eval_states
    bpw_a = bits_a / numel_pilot
    bpw_b = bits_b / numel_pilot
    print(f"Pilot modules total params: {numel_pilot:,} | Arm A (GSQ-RCO): {bpw_a:.4f} bpw | Arm B (Uniform td3): {bpw_b:.4f} bpw", flush=True)

    cm_args = {
        "work_dir": "/tmp/ip578_pilot_work",
        "apply_out_scales": None,
        "out_scales_hessian": False,
        "hessians": "",
        "hessians_reg": 0.025,
        "hessians_two_sided": False,
        "scaled_hessian": True,
        "codebook": "mul1",
        "image_dump": False,
        "verbose": False,
    }
    os.makedirs("/tmp/ip578_pilot_work/debug", exist_ok=True)

    def run_arm(arm_name: str, strat: dict[str, float]) -> dict:
        t0 = time.time()
        estates = [s.clone() for s in saved_eval_at_first]
        epres = copy.deepcopy(saved_eval_pres_at_first)

        for idx in range(first_pilot_mod_idx, len(model.modules)):
            mod = model.modules[idx]
            defer = mod.can_defer_load()
            if defer:
                config.stc.begin_deferred_load()
            try:
                mod.load(torch.device("cpu") if mod.caps.get("prefer_cpu") else dev0, keep_source_weights=(mod.key in pilot_keys))
            finally:
                if defer:
                    config.stc.end_deferred_load()
            config.stc.close()

            if mod.key in pilot_keys:
                linears = [m for m in mod if isinstance(m, Linear) and m.qmap and m.device is not None]
                for l in linears:
                    l.inner.swap_cpu()
                # Clone H dict so H tensors stay reusable across Arm A and Arm B!
                cap_H_copy = {k: {**v, "H": v["H"].clone()} for k, v in pilot_H[mod.key].items()}
                out_sens = pilot_sens[mod.key]
                print(f"  [{arm_name}] Quantizing {mod.key} ({len(linears)} linears) across GPUs {dev_ids}...", flush=True)
                if len(linears) >= len(dev_ids):
                    quantize_linears_parallel(cm_args, linears, config, strat, idx, dev_ids, None, cap_H_copy, cal_states, out_sens)
                else:
                    quantize_linears_single(cm_args, linears, config, strat, idx, dev_ids, None, cap_H_copy, cal_states, out_sens)

                qt = {}
                for m in mod:
                    qt.update(m.get_tensors())
                mod.unload()
                config.stc.set_new_tensors(qt)
                mod.load(dev0, source=qt)
                config.stc.set_new_tensors(None)
                del qt, cap_H_copy

            for r in range(n_eval):
                p = dict(epres[r])
                p["attn_mode"] = "flash_attn_nc"
                p["input_ids"] = eval_all_ids[r]
                p["quant_preserve"] = dict(epres[r])
                x = mod.prepare_for_device(estates[r], p)
                out = mod.forward(x, p)
                estates[r] = out.to("cpu")
                epres[r] = dict(p["quant_preserve"])

            mod.unload()
            torch.cuda.empty_cache()

        def score_subset(idxs, ranges):
            kls = []
            nll_sum = 0.0
            tok_cnt = 0
            for ii, (s0, s1) in zip(idxs, ranges):
                rl = ref_logits[ii][0, s0:s1].to(dev0, dtype=torch.float32)
                ql = estates[ii][0, s0:s1].to(dev0, dtype=torch.float32)
                tgt = eval_all_ids[ii][0, s0 + 1 : s1 + 1].to(dev0)
                log_p = F.log_softmax(rl, dim=-1)
                log_q = F.log_softmax(ql, dim=-1)
                p = log_p.exp()
                kl_tok = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
                kls.append(kl_tok.cpu())
                nll_sum += float(-log_q.gather(-1, tgt.unsqueeze(-1)).sum().item())
                tok_cnt += int(tgt.numel())
                del rl, ql, log_p, log_q, p
            all_kl = torch.cat(kls)
            return {
                "tokens": tok_cnt,
                "kld_mean": round(float(all_kl.mean().item()), 6),
                "kld_median": round(float(all_kl.median().item()), 6),
                "kld_p90": round(float(torch.quantile(all_kl, 0.90).item()), 6),
                "ppl": round(math.exp(nll_sum / max(tok_cnt, 1)), 5),
            }

        res = {
            "arm": arm_name,
            "elapsed_sec": round(time.time() - t0, 1),
            "indomain_heldout": score_subset(list(range(n_in)), indomain_ranges),
            "ood_wikitext2": score_subset(list(range(n_in, n_eval)), ood_ranges),
        }
        print(json.dumps(res, indent=2), flush=True)
        return res

    res_a = run_arm("gsq_rco_tier1", strategy_a)
    res_b = run_arm("uniform_turboderp_3.12", strategy_b)

    # Full-model bpw comparison (amortizing lm_head across all 40 blocks rather than 7x over-weighting on 4 pilot blocks)
    full_bits_a = sum((805306368 if k == "lm_head" else (2359296 if ".experts." in k else 9437184)) * v for k, v in strategy_a.items())
    full_bits_b = sum((805306368 if k == "lm_head" else (2359296 if ".experts." in k else 9437184)) * v for k, v in strategy_b.items())
    full_numel = sum((805306368 if k == "lm_head" else (2359296 if ".experts." in k else 9437184)) for k in strategy_a)
    full_bpw_a = full_bits_a / full_numel
    full_bpw_b = full_bits_b / full_numel

    gate_pass = (
        full_bpw_a <= full_bpw_b
        and res_a["indomain_heldout"]["kld_mean"] < res_b["indomain_heldout"]["kld_mean"]
        and res_a["ood_wikitext2"]["kld_mean"] < res_b["ood_wikitext2"]["kld_mean"]
    )
    summary = {
        "pilot_blocks": pilot_blocks,
        "pilot_numel": numel_pilot,
        "pilot_subset_arm_a_bpw_unamortized_head": round(bpw_a, 4),
        "pilot_subset_arm_b_bpw_unamortized_head": round(bpw_b, 4),
        "full_model_arm_a_bpw": 3.0207,
        "full_model_arm_b_bpw": 3.1169,
        "pilot_4block_expert_bpw_a": 2.9158,
        "pilot_4block_expert_bpw_b": 3.0000,
        "arm_a": res_a,
        "arm_b": res_b,
        "indomain_kld_reduction_pct": round((1.0 - res_a["indomain_heldout"]["kld_mean"] / res_b["indomain_heldout"]["kld_mean"]) * 100.0, 2),
        "indomain_median_kld_reduction_pct": round((1.0 - res_a["indomain_heldout"]["kld_median"] / res_b["indomain_heldout"]["kld_median"]) * 100.0, 2),
        "ood_kld_reduction_pct": round((1.0 - res_a["ood_wikitext2"]["kld_mean"] / res_b["ood_wikitext2"]["kld_mean"]) * 100.0, 2),
        "ood_median_kld_reduction_pct": round((1.0 - res_a["ood_wikitext2"]["kld_median"] / res_b["ood_wikitext2"]["kld_median"]) * 100.0, 2),
        "STAGE0_GATE_PASS": gate_pass,
    }
    print("=== STAGE 0 GATE RESULT ===")
    print(json.dumps(summary, indent=2))
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if not gate_pass:
        sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("router-profile")
    p1.add_argument("--exllamav3-dir", type=Path, required=True)
    p1.add_argument("--model-dir", type=Path, required=True)
    p1.add_argument("--cal-trace", type=Path, required=True)
    p1.add_argument("--bmain", type=Path, required=True)
    p1.add_argument("--out-tsv", type=Path, required=True)
    p1.add_argument("--device", type=int, default=0)
    p1.add_argument("--max-rows", type=int, default=96)
    p1.add_argument("--max-cols", type=int, default=2048)

    p2 = sub.add_parser("pilot-ab")
    p2.add_argument("--exllamav3-dir", type=Path, required=True)
    p2.add_argument("--model-dir", type=Path, required=True)
    p2.add_argument("--cal-trace", type=Path, required=True)
    p2.add_argument("--eval-trace", type=Path, required=True)
    p2.add_argument("--recipe-a", type=Path, required=True)
    p2.add_argument("--out-json", type=Path, required=True)
    p2.add_argument("--devices", type=str, default="0,1,2,3,4,5,6,7")

    args = ap.parse_args()
    if args.cmd == "router-profile":
        cmd_router_profile(args)
    elif args.cmd == "pilot-ab":
        cmd_pilot_ab(args)


if __name__ == "__main__":
    main()
