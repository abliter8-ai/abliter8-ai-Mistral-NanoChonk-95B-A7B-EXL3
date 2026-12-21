#!/usr/bin/env python3
"""
IP-578: Deterministic GSQ-RCO -> ExLlamaV3 (-cb mul1) per-tensor YAML recipe generator
for mistralai/NemoChonk-Nano-95B-A7B-Preview (NemoChonkForConditionalGeneration).

Combines:
  1. Dense trunk sensitivity profile from IP-572/573 (prices-88.json + rco03/A4),
     enforcing >= 4 bpw floor on all BF16 dense trunk projections and GEMM-fusion ties
     across sibling mixer inputs (q_proj, k_proj, v_proj[, o_gate_proj]) and FFN pairs.
  2. Multi-domain routed-expert importance(l, e) = read_freq(l, e) * depth_weight(l),
     blending our 287.1M-token (56.1M decode-read) b-main trace with an optional public
     general/STEM/multilingual/code trace (--public-counts) and IP-573 expert-screen
     layer-depth sensitivity weights.
  3. ExLlamaV3 mul1 legal rates: HALF_RATES = (1.5, 2.5, 3.5) plus integers 1..8, 16.
     Enforces hard 2.0 bpw floor on all routed experts (zero 1.0/1.5 bpw collapse) and
     4.0 bpw ceiling on routed experts (source is native 4.25 bpw OCP MXFP4).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import re
from pathlib import Path

HYBRID_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
IP573_CKPT_LAYERS = [
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36,
    39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66,
]
LEGAL_MUL1_RATES = {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 16}

# Model geometry (all multiples of 128 -> zero ExLlamaV3 padding delta)
H = 3072
I_DENSE = 12288
L_LAT = 768
I_MOE = 4096
N_EXPERTS = 512
VOCAB = 262144
DQ_GDP, DK_GDP, DV_GDP, DO_GDP = 3072, 9216, 4608, 1536
DQ_MQA, DK_MQA, DV_MQA, DO_MQA = 4096, 256, 256, 4096


def parse_hybrid_layer_pattern(pattern: str = HYBRID_PATTERN) -> list[dict]:
    blocks: list[dict] = []
    for sublayer_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({
                "block_idx": len(blocks),
                "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                "mixer_sublayer_idx": sublayer_idx,
                "ffn_type": "none",
                "ffn_sublayer_idx": None,
            })
        elif ch in ("-", "E"):
            if not blocks or blocks[-1]["ffn_type"] != "none":
                raise ValueError(f"Malformed hybrid_layer_pattern at {sublayer_idx}")
            blocks[-1]["ffn_type"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
        else:
            raise ValueError(f"Unknown pattern char: {ch!r}")
    return blocks


def build_budgeted_shapes(blocks: list[dict]) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {}
    for b in blocks:
        bi = b["block_idx"]
        pfx = f"model.language_model.layers.{bi}"
        if b["mixer_type"] == "gdp":
            shapes[f"{pfx}.mixer.q_proj"] = (H, DQ_GDP)
            shapes[f"{pfx}.mixer.k_proj"] = (H, DK_GDP)
            shapes[f"{pfx}.mixer.v_proj"] = (H, DV_GDP)
            shapes[f"{pfx}.mixer.o_gate_proj"] = (H, DO_GDP)
            shapes[f"{pfx}.mixer.o_proj"] = (DO_GDP, H)
        else:
            shapes[f"{pfx}.mixer.q_proj"] = (H, DQ_MQA)
            shapes[f"{pfx}.mixer.k_proj"] = (H, DK_MQA)
            shapes[f"{pfx}.mixer.v_proj"] = (H, DV_MQA)
            shapes[f"{pfx}.mixer.o_proj"] = (DO_MQA, H)

        if b["ffn_type"] == "dense":
            shapes[f"{pfx}.ffn.w1"] = (H, I_DENSE)
            shapes[f"{pfx}.ffn.w2"] = (I_DENSE, H)
        elif b["ffn_type"] == "moe":
            shapes[f"{pfx}.ffn.routed_expert_down_proj"] = (H, L_LAT)
            shapes[f"{pfx}.ffn.routed_expert_up_proj"] = (L_LAT, H)
            shapes[f"{pfx}.ffn.shared_w1"] = (H, I_MOE)
            shapes[f"{pfx}.ffn.shared_w2"] = (I_MOE, H)
            for e in range(N_EXPERTS):
                shapes[f"{pfx}.ffn.experts.{e}.w1"] = (L_LAT, I_MOE)
                shapes[f"{pfx}.ffn.experts.{e}.w2"] = (I_MOE, L_LAT)
    return shapes


def load_bmain_counts(path: Path) -> dict[tuple[int, int], float]:
    """Load 28x512 expert counts from bmain.tsv, blending 0.6*decode_reads + 0.4*(dt+pt)."""
    raw_decode: dict[tuple[int, int], float] = {}
    raw_total: dict[tuple[int, int], float] = {}
    layer_dec_sum = [0.0] * 28
    layer_tot_sum = [0.0] * 28

    with path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        assert header[:4] == ["layer", "ckpt_layer", "expert", "decode_reads"], f"Unexpected header: {header}"
        for line in f:
            if not line.strip():
                continue
            parts = [int(x) for x in line.strip().split("\t")]
            l, ck, e, dr, dt, pt = parts[:6]
            assert IP573_CKPT_LAYERS[l] == ck, f"Layer {l} ckpt_layer {ck} != {IP573_CKPT_LAYERS[l]}"
            raw_decode[(l, e)] = float(dr)
            raw_total[(l, e)] = float(dt + pt)
            layer_dec_sum[l] += float(dr)
            layer_tot_sum[l] += float(dt + pt)

    assert len(raw_decode) == 28 * N_EXPERTS
    # Per-layer Laplace-smoothed normalized frequency (sums to 1.0 per layer)
    eps = 1e-4 / N_EXPERTS
    freq: dict[tuple[int, int], float] = {}
    for l in range(28):
        for e in range(N_EXPERTS):
            fd = raw_decode[(l, e)] / max(layer_dec_sum[l], 1.0)
            ft = raw_total[(l, e)] / max(layer_tot_sum[l], 1.0)
            freq[(l, e)] = 0.65 * fd + 0.35 * ft + eps
    return freq


def load_public_counts(path: Path) -> dict[tuple[int, int], float]:
    """Load optional (moe_idx, expert, count) TSV from Stage 0 public calibration trace."""
    counts: dict[tuple[int, int], float] = {}
    layer_sum = [0.0] * 28
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("layer"):
                continue
            parts = line.strip().split("\t")
            l, e, c = int(parts[0]), int(parts[1]), float(parts[2])
            counts[(l, e)] = c
            layer_sum[l] += c
    eps = 1e-4 / N_EXPERTS
    freq: dict[tuple[int, int], float] = {}
    for l in range(28):
        for e in range(N_EXPERTS):
            freq[(l, e)] = counts.get((l, e), 0.0) / max(layer_sum[l], 1.0) + eps
    return freq


def moe_layer_depth_weight(block_idx: int) -> float:
    """
    Empirical layer-depth sensitivity multiplier derived from IP-573 prices-88.json
    and expert-screen.md (where HF 3..19 carry ~2x-3x higher KL/bit than HF 29..37,
    and HF 22 recovered 1.89x docs+kanban KL and 2.85x Hermes KL vs HF 29 at equal experts).
    Kept bounded in [0.62, 1.42] so hot experts in late layers still beat cold experts in early layers.
    """
    if block_idx <= 10:      # Quartile r0 (HF 3..10)
        return 1.38
    elif block_idx <= 20:    # Quartile r1 (HF 12..20)
        return 1.42
    elif block_idx <= 26:    # Upper r2 (HF 22..25, incl. HF 22 MQA+MoE)
        return 1.12
    elif block_idx <= 31:    # Lower r2 (HF 27..30, incl. HF 29)
        return 0.82
    else:                    # Quartile r3 (HF 32..37)
        return 0.65


def assign_dense_bitrates(blocks: list[dict], tier: int) -> dict[str, int]:
    """
    Assign integer bitrates in {4, 5, 6, 7, 8} to all 312 dense trunk Linear tensors,
    guided by IP-573 prices-88.json marginal KL-per-weight rankings:
      Sensitivity/weight order:
        1. routed_expert_{down,up}_proj (lat-r0/r1 ~ 6.9e-10 KL/w) & mixer.o_proj (wo-r1 ~ 8.1e-10 KL/w)
        2. sparse_mqa q/k/v (mqa-r0/r1 ~ 5.6e-10 KL/w)
        3. shared_{w1,w2} (shared-r1 ~ 1.2e-10 KL/w, 100% active every token)
        4. dense ffn.{w1,w2} (ffn-lo 0,1 >> ffn-hi 38,39)
        5. gdp q/k/v/o_gate (gdp-r2/r3 ~ 0.12e-10 KL/w — 57x less sensitive/bit than lat/wo!)
    Ties q_proj, k_proj, v_proj (and o_gate_proj) within each mixer so fused GEMMs stay active.
    """
    out: dict[str, int] = {}
    for b in blocks:
        bi = b["block_idx"]
        pfx = f"model.language_model.layers.{bi}"
        q_idx = 0 if bi < 10 else (1 if bi < 20 else (2 if bi < 30 else 3))

        if tier == 1:
            # Tier 1 (~3.1 bpw overall): strong dense trunk protection, zero 7-bpw GDP waste
            gdp_in = (6, 6, 5, 5)[q_idx]
            mqa_in = (7, 7, 6, 6)[q_idx]
            wo_bits = (7, 8, 6, 6)[q_idx]
            lat_bits = (8, 8, 7, 6)[q_idx]
            sh_bits = (6, 6, 6, 5)[q_idx]
            dffn_bits = 6 if bi < 20 else 5
        elif tier == 2:
            # Tier 2 (~2.13 bpw overall, 24 GB target): >= 4 bpw floor everywhere on dense trunk
            gdp_in = (5, 5, 4, 4)[q_idx]
            mqa_in = (6, 6, 5, 5)[q_idx]
            wo_bits = (6, 6, 5, 5)[q_idx]
            lat_bits = (6, 6, 6, 5)[q_idx]
            sh_bits = (5, 5, 5, 4)[q_idx]
            dffn_bits = 5 if bi < 20 else 4
        else:
            raise ValueError(f"Unknown tier: {tier}")

        if b["mixer_type"] == "gdp":
            for proj in ("q_proj", "k_proj", "v_proj", "o_gate_proj"):
                out[f"{pfx}.mixer.{proj}"] = gdp_in
            out[f"{pfx}.mixer.o_proj"] = wo_bits
        else:
            for proj in ("q_proj", "k_proj", "v_proj"):
                out[f"{pfx}.mixer.{proj}"] = mqa_in
            out[f"{pfx}.mixer.o_proj"] = max(wo_bits, mqa_in)

        if b["ffn_type"] == "dense":
            out[f"{pfx}.ffn.w1"] = dffn_bits
            out[f"{pfx}.ffn.w2"] = dffn_bits
        elif b["ffn_type"] == "moe":
            out[f"{pfx}.ffn.routed_expert_down_proj"] = lat_bits
            out[f"{pfx}.ffn.routed_expert_up_proj"] = lat_bits
            out[f"{pfx}.ffn.shared_w1"] = sh_bits
            out[f"{pfx}.ffn.shared_w2"] = sh_bits

    return out


def assign_expert_bitrates(
    moe_blocks: list[dict],
    freq: dict[tuple[int, int], float],
    tier_buckets: list[tuple[float, float]],
) -> dict[str, float]:
    """
    Rank all 28 * 512 = 14,336 routed expert pairs by importance(l, e) = freq(l, e) * depth_weight(block_idx)
    and assign mul1 bitrates in {2, 2.5, 3, 3.5, 4} according to tier_buckets = [(frac, bpw), ...].
    Ties w1 and w2 of every expert (l, e) to the exact same bitrate.
    """
    assert abs(sum(f for f, _ in tier_buckets) - 1.0) < 1e-6
    scored = []
    for moe_idx, b in enumerate(moe_blocks):
        w_depth = moe_layer_depth_weight(b["block_idx"])
        for e in range(N_EXPERTS):
            imp = freq[(moe_idx, e)] * w_depth
            scored.append((imp, moe_idx, b["block_idx"], e))

    # Deterministic sort: highest importance first
    scored.sort(key=lambda x: (-x[0], x[2], x[3]))
    n_total = len(scored)
    assert n_total == 28 * N_EXPERTS

    out: dict[str, float] = {}
    cursor = 0
    cum_frac = 0.0
    for idx_b, (frac, bpw) in enumerate(tier_buckets):
        assert bpw in LEGAL_MUL1_RATES and 2.0 <= bpw <= 4.0
        cum_frac += frac
        end = n_total if idx_b == len(tier_buckets) - 1 else round(cum_frac * n_total)
        rate = int(bpw) if float(bpw).is_integer() else float(bpw)
        for _, _, bi, e in scored[cursor:end]:
            pfx = f"model.language_model.layers.{bi}.ffn.experts.{e}"
            out[f"{pfx}.w1"] = rate
            out[f"{pfx}.w2"] = rate
        cursor = end
    assert cursor == n_total
    return out


def validate_recipe_dict(
    recipe_tensors: dict[str, float],
    shapes: dict[str, tuple[int, int]],
) -> tuple[float, dict]:
    """Replicate exllamav3.conversion.allocation.create_q_strategy_from_recipe validation."""
    missing = [k for k in shapes if k not in recipe_tensors]
    unknown = [k for k in recipe_tensors if k not in shapes]
    bad_rates = [(k, v) for k, v in recipe_tensors.items() if v not in LEGAL_MUL1_RATES]
    if missing or unknown or bad_rates:
        raise ValueError(f"Validation failed: missing={len(missing)}, unknown={len(unknown)}, bad={bad_rates[:5]}")

    sum_numel = 0
    sum_bits = 0.0
    for k, (inf, outf) in shapes.items():
        bpw = recipe_tensors[k]
        numel = inf * outf
        if bpw <= 8:
            sum_numel += numel
            sum_bits += numel * bpw
    achieved_bpw = sum_bits / sum_numel
    return achieved_bpw, {"sum_numel": sum_numel, "sum_bits": sum_bits}


def estimate_checkpoint_gib(
    recipe_tensors: dict[str, float],
    shapes: dict[str, tuple[int, int]],
    head_bits: int,
    mtp_expert_bits: float,
    s125_bf16_mtp_dense: bool = True,
    vision_bits: int = 6,
) -> dict[str, float]:
    def tb(inf: int, outf: int, bpw: float) -> int:
        if bpw == 16:
            return inf * outf * 2
        return int(inf * outf * bpw / 8) + (inf + outf) * 2 + 4

    exp_b = sum(tb(*shapes[k], recipe_tensors[k]) for k in shapes if ".experts." in k)
    den_b = sum(tb(*shapes[k], recipe_tensors[k]) for k in shapes if ".experts." not in k)
    head_b = tb(H, VOCAB, head_bits)

    # MTP: 18 s125 dense/router tensors (154,183,120 B exact BF16/F32) + DSA indexer (~4 MB) + 512 MTP experts
    mtp_exp_b = 512 * 2 * tb(L_LAT, I_MOE, mtp_expert_bits)
    if s125_bf16_mtp_dense:
        mtp_den_b = 154_183_120 + 4_200_000
    else:
        mtp_den_b = 65_000_000

    # Pixtral 30L vision @ 6 bpw = 0.368 GiB; fixed non-trellis (1.500 GiB CPU embed_tokens + 0.049 GiB GPU norms/routers)
    vis_gib = 0.368 if vision_bits == 6 else (0.980 if vision_bits == 16 else 0.368 * vision_bits / 6.0)
    fixed_cpu_embed_gib = 1.500
    fixed_gpu_misc_gib = 0.049

    gib = 1024 ** 3
    gpu_text_only_gib = (exp_b + den_b + head_b) / gib + fixed_gpu_misc_gib
    gpu_with_mtp_gib = gpu_text_only_gib + (mtp_exp_b + mtp_den_b) / gib
    total_disk_gib = gpu_with_mtp_gib + fixed_cpu_embed_gib + vis_gib

    return {
        "routed_experts_gib": exp_b / gib,
        "dense_trunk_gib": den_b / gib,
        "lm_head_gib": head_b / gib,
        "mtp_gib": (mtp_exp_b + mtp_den_b) / gib,
        "vision_gib": vis_gib,
        "gpu_resident_no_mtp_gib": gpu_text_only_gib,
        "gpu_resident_with_mtp_gib": gpu_with_mtp_gib,
        "total_checkpoint_disk_gib": total_disk_gib,
    }


def write_recipe_yaml(path: Path, achieved_bpw: float, head_bits: int, tensors: dict[str, float], comment: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"# {comment}\n")
        f.write(f"target_bpw: {achieved_bpw:.4f}\n")
        f.write(f"achieved_bpw: {achieved_bpw:.4f}\n")
        f.write(f"head_bits: {head_bits}\n")
        f.write("tensors:\n")
        for k, v in tensors.items():
            v_str = f"{int(v)}" if float(v).is_integer() else f"{v:.1f}"
            f.write(f"  {k}: {v_str}\n")


def summarize_tier(
    name: str,
    moe_blocks: list[dict],
    freq: dict[tuple[int, int], float],
    tensors: dict[str, float],
    achieved_bpw: float,
    sizes: dict[str, float],
    head_bits: int,
) -> dict:
    # Compute active read-weighted expert bpw
    total_w = 0.0
    weighted_bpw = 0.0
    hist: dict[float, int] = {}
    read_share_by_bpw: dict[float, float] = {}
    for moe_idx, b in enumerate(moe_blocks):
        bi = b["block_idx"]
        for e in range(N_EXPERTS):
            bpw = float(tensors[f"model.language_model.layers.{bi}.ffn.experts.{e}.w1"])
            f_le = freq[(moe_idx, e)]
            total_w += f_le
            weighted_bpw += f_le * bpw
            hist[bpw] = hist.get(bpw, 0) + 1
            read_share_by_bpw[bpw] = read_share_by_bpw.get(bpw, 0.0) + f_le

    stored_exp_bpw = sum(k * c for k, c in hist.items()) / (28 * N_EXPERTS)
    active_exp_bpw = weighted_bpw / total_w
    read_pct = {str(k): round(v / total_w * 100.0, 2) for k, v in sorted(read_share_by_bpw.items())}
    count_pct = {str(k): f"{c} ({c/(28*N_EXPERTS)*100:.1f}%)" for k, c in sorted(hist.items())}

    summary = {
        "name": name,
        "achieved_bpw": round(achieved_bpw, 4),
        "head_bits": head_bits,
        "stored_expert_bpw": round(stored_exp_bpw, 4),
        "active_read_weighted_expert_bpw": round(active_exp_bpw, 4),
        "expert_pair_counts": count_pct,
        "active_read_share_pct_by_bpw": read_pct,
        "sizes_gib": {k: round(v, 3) for k, v in sizes.items()},
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmain", type=Path, default=None, help="Optional primary decode/prompt routing counts TSV")
    ap.add_argument("--public-counts", type=Path, default=None, help="Public trace expert counts TSV (e.g. data/public_expert_counts.tsv)")
    ap.add_argument("--public-weight", type=float, default=0.50, help="Blend weight when both --bmain and --public-counts are provided (default 0.50)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for YAML recipes and summary JSON")
    args = ap.parse_args()

    blocks = parse_hybrid_layer_pattern(HYBRID_PATTERN)
    moe_blocks = [b for b in blocks if b["ffn_type"] == "moe"]
    assert [b["mixer_sublayer_idx"] for b in moe_blocks] == IP573_CKPT_LAYERS, "MoE sublayer alignment mismatch!"
    shapes = build_budgeted_shapes(blocks)
    assert len(shapes) == 28984

    if args.bmain is not None and args.bmain.exists():
        freq_bmain = load_bmain_counts(args.bmain)
        if args.public_counts is not None and args.public_counts.exists():
            freq_pub = load_public_counts(args.public_counts)
            w = args.public_weight
            freq = {k: (1.0 - w) * freq_bmain[k] + w * freq_pub[k] for k in freq_bmain}
            blend_tag = f"blended ({1-w:.2f} bmain + {w:.2f} public)"
        else:
            freq = freq_bmain
            blend_tag = "bmain-only"
    elif args.public_counts is not None and args.public_counts.exists():
        freq = load_public_counts(args.public_counts)
        blend_tag = "public-only"
    else:
        raise SystemExit("Provide at least one existing counts TSV via --public-counts or --bmain.")

    # Tier 1: High-Throughput TensorFold / 48GB+ (~3.02 bpw, strictly smaller than turboderp sc_3.12bpw 37.71 GiB
    # while delivering ~3.60 bpw active read-weighted expert precision, 8-bpw lm_head, and BF16 s125 MTP)
    tier1_buckets = [
        (0.20, 4.0),   # Top 20% hot experts (~57% of reads) at native 4.0 bpw ceiling
        (0.18, 3.5),   # Next 18% warm experts (~20% of reads -> ~77% at 3.5-4.0 bpw) at 3.5 bpw
        (0.16, 3.0),   # Middle 16% experts (~12% of reads) at 3.0 bpw
        (0.18, 2.5),   # Cool 18% experts (~8% of reads) at 2.5 bpw
        (0.28, 2.0),   # Coldest 28% tail experts (~3% of reads) at 2.0 bpw floor
    ]
    t1_dense = assign_dense_bitrates(blocks, tier=1)
    t1_experts = assign_expert_bitrates(moe_blocks, freq, tier1_buckets)
    t1_tensors = {**t1_dense, **t1_experts}
    t1_bpw, _ = validate_recipe_dict(t1_tensors, shapes)
    t1_head = 8
    t1_sizes = estimate_checkpoint_gib(t1_tensors, shapes, head_bits=t1_head, mtp_expert_bits=3.0)

    # Tier 1 v2: 2.5 bpw hard cold-expert floor + 6-bpw lm_head (~3.15-3.16 bpw overall,
    # eliminates 2.0-bpw cold-expert P99 KLD tail while staying near sc_3.12bpw VRAM)
    tier1_v2_buckets = [
        (0.20, 4.0),   # Top 20% hot experts at 4.0 bpw
        (0.18, 3.5),   # Next 18% warm experts at 3.5 bpw
        (0.16, 3.0),   # Middle 16% experts at 3.0 bpw
        (0.46, 2.5),   # Remaining 46% cool/cold experts at hard 2.5 bpw floor
    ]
    t1v2_dense = assign_dense_bitrates(blocks, tier=1)
    t1v2_experts = assign_expert_bitrates(moe_blocks, freq, tier1_v2_buckets)
    t1v2_tensors = {**t1v2_dense, **t1v2_experts}
    t1v2_bpw, _ = validate_recipe_dict(t1v2_tensors, shapes)
    t1v2_head = 6
    t1v2_sizes = estimate_checkpoint_gib(t1v2_tensors, shapes, head_bits=t1v2_head, mtp_expert_bits=3.0)

    # Tier 2: Consumer 16/24 GB RTX 3090 (~2.18 bpw per IP-578, ~24.59 GiB GPU-resident weights,
    # zero <2.0 bpw experts, 6-bpw lm_head, >=4-bpw dense trunk)
    tier2_buckets = [
        (0.04, 3.0),   # Top 4% ultra-hot early/mid experts (~22% of reads) at 3.0 bpw
        (0.10, 2.5),   # Next 10% hot experts (~23% of reads -> ~45% of reads > 2 bpw!) at 2.5 bpw
        (0.86, 2.0),   # Remaining 86% experts at hard 2.0 bpw floor (zero 1.0/1.5 bpw collapse)
    ]
    t2_dense = assign_dense_bitrates(blocks, tier=2)
    t2_experts = assign_expert_bitrates(moe_blocks, freq, tier2_buckets)
    t2_tensors = {**t2_dense, **t2_experts}
    t2_bpw, _ = validate_recipe_dict(t2_tensors, shapes)
    t2_head = 6
    t2_sizes = estimate_checkpoint_gib(t2_tensors, shapes, head_bits=t2_head, mtp_expert_bits=2.0)

    p1 = args.out_dir / "recipe_tier1_tf.yaml"
    p1v2 = args.out_dir / "recipe_tier1_v2_25floor.yaml"
    p2 = args.out_dir / "recipe_tier2_24g.yaml"
    write_recipe_yaml(p1, t1_bpw, t1_head, t1_tensors, f"IP-578 Tier 1 TensorFold High-Throughput EXL3 mul1 ({blend_tag})")
    write_recipe_yaml(p1v2, t1v2_bpw, t1v2_head, t1v2_tensors, f"IP-578 Tier 1 v2 2.5bpw-Floor + 6b-Head EXL3 mul1 ({blend_tag})")
    write_recipe_yaml(p2, t2_bpw, t2_head, t2_tensors, f"IP-578 Tier 2 Consumer 16/24GB EXL3 mul1 ({blend_tag})")

    s1 = summarize_tier("tier1_tf", moe_blocks, freq, t1_tensors, t1_bpw, t1_sizes, t1_head)
    s1v2 = summarize_tier("tier1_v2_25floor", moe_blocks, freq, t1v2_tensors, t1v2_bpw, t1v2_sizes, t1v2_head)
    s2 = summarize_tier("tier2_24g", moe_blocks, freq, t2_tensors, t2_bpw, t2_sizes, t2_head)

    with (args.out_dir / "recipe_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"blend": blend_tag, "tier1": s1, "tier1_v2": s1v2, "tier2": s2}, f, indent=2)


if __name__ == "__main__":
    main()
