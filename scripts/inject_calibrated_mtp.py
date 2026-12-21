#!/usr/bin/env python3
"""
IP-578: Calibrated MTP Head Packer & Post-Quant BF16 Restorer for NemoChonk-Nano-95B-A7B-Preview.

Modes:
  1. `pack-hf`: Combines our 18 calibrated Depth-5 BF16/FP32 MTP tensors (`s125.safetensors`) with
     Mistral's consolidated MTP DSA indexer tensors (from consolidated-00001 & 00003) and 512 native
     MXFP4 MTP routed experts (from consolidated-00003 & 00004, stacked into 3D HF tensors
     `mtp.layers.0.ffn.experts_{w1,w2}_{weight,scale}`) into a single self-contained HF shard
     `model-00015-mtp-s125.safetensors` (~1.87 GB). Pure Python stdlib (zero torch/numpy dependency).

  2. `attach-hf`: Attaches `model-00015-mtp-s125.safetensors` to an `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`
     directory by updating `model.safetensors.index.json` and enabling `mtp_num_hidden_layers: 1`
     (`mtp_depth: 3`, `mtp_is_moe: true`, `mtp_shortcut_moe: true`) in `config.json`.

  3. `restore-s125-bf16`: After `exllamav3/convert.py` finishes compiling an EXL3 checkpoint, optionally
     replaces the quantized `.trellis/.suh/.svh/.mul1` entries of the 9 calibrated `s125` MTP dense
     Linear projections (`mtp.fc`, `mtp.layers.0.mixer.{q,k,v,o}_proj`, `mtp.layers.0.ffn.{routed_expert_down_proj,
     routed_expert_up_proj,shared_w1,shared_w2}`) with their exact unquantized BF16 `s125` `.weight` tensors
     (+93 MB total), leaving the 512 MTP routed experts in compact EXL3 `mul1` (3 bpw Tier 1 / 2 bpw Tier 2).
     Compatible out-of-the-box with BOTH ExLlamaV3 (`Linear.load_fp16`) and TensorFold CUDA (`LBF11`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

# 18 calibrated tensors in s125.safetensors -> HF NemoChonkMTPModel key names
S125_TO_HF = {
    "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight",
    "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
    "mtp_linear.weight": "mtp.fc.weight",
    "mtp_norm.weight": "mtp.norm.weight",
    "mtp_layers.0.attention_norm.weight": "mtp.layers.0.attention_norm.weight",
    "mtp_layers.0.attention.wq.weight": "mtp.layers.0.mixer.q_proj.weight",
    "mtp_layers.0.attention.wk.weight": "mtp.layers.0.mixer.k_proj.weight",
    "mtp_layers.0.attention.wv.weight": "mtp.layers.0.mixer.v_proj.weight",
    "mtp_layers.0.attention.wo.weight": "mtp.layers.0.mixer.o_proj.weight",
    "mtp_layers.0.ffn_norm.weight": "mtp.layers.0.ffn_norm.weight",
    "mtp_layers.0.shortcut_moe_pre_norm.weight": "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight",
    "mtp_layers.0.gate.weight": "mtp.layers.0.ffn.gate.weight",
    "mtp_layers.0.router_biases": "mtp.layers.0.ffn.router_biases",
    "mtp_layers.0.routed_expert_down_proj.weight": "mtp.layers.0.ffn.routed_expert_down_proj.weight",
    "mtp_layers.0.routed_expert_norm.weight": "mtp.layers.0.ffn.routed_expert_norm.weight",
    "mtp_layers.0.routed_expert_up_proj.weight": "mtp.layers.0.ffn.routed_expert_up_proj.weight",
    "mtp_layers.0.shared_experts.w1.weight": "mtp.layers.0.ffn.shared_w1.weight",
    "mtp_layers.0.shared_experts.w2.weight": "mtp.layers.0.ffn.shared_w2.weight",
}

# 7 DSA Lightning Indexer tensors from Mistral consolidated shards -> HF NemoChonkMTPModel key names
CONSOLIDATED_INDEXER_TO_HF = {
    "mtp_layers.0.attention.indexer.k_norm.bias": "mtp.layers.0.mixer.indexer_k_norm.bias",
    "mtp_layers.0.attention.indexer.k_norm.weight": "mtp.layers.0.mixer.indexer_k_norm.weight",
    "mtp_layers.0.attention.indexer.q_input_norm.bias": "mtp.layers.0.mixer.indexer_q_input_norm.bias",
    "mtp_layers.0.attention.indexer.q_input_norm.weight": "mtp.layers.0.mixer.indexer_q_input_norm.weight",
    "mtp_layers.0.attention.indexer.weights_proj.weight": "mtp.layers.0.mixer.indexer_weights_proj.weight",
    "mtp_layers.0.attention.indexer.wk.weight": "mtp.layers.0.mixer.indexer_wk.weight",
    "mtp_layers.0.attention.indexer.wq_b.weight": "mtp.layers.0.mixer.indexer_wq_b.weight",
}

# 9 Linear modules inside s125 that convert.py quantizes unless restored to exact BF16
S125_LINEAR_PREFIXES = [
    "mtp.fc",
    "mtp.layers.0.mixer.q_proj",
    "mtp.layers.0.mixer.k_proj",
    "mtp.layers.0.mixer.v_proj",
    "mtp.layers.0.mixer.o_proj",
    "mtp.layers.0.ffn.routed_expert_down_proj",
    "mtp.layers.0.ffn.routed_expert_up_proj",
    "mtp.layers.0.ffn.shared_w1",
    "mtp.layers.0.ffn.shared_w2",
]


class SafetensorReader:
    def __init__(self, path: Path):
        self.path = path
        self.fp = path.open("rb")
        hdr_len = struct.unpack("<Q", self.fp.read(8))[0]
        self.header = json.loads(self.fp.read(hdr_len))
        self.data_base = 8 + hdr_len

    def has(self, key: str) -> bool:
        return key in self.header and key != "__metadata__"

    def info(self, key: str) -> dict:
        return self.header[key]

    def read_bytes(self, key: str) -> bytes:
        s, e = self.header[key]["data_offsets"]
        self.fp.seek(self.data_base + s)
        buf = self.fp.read(e - s)
        assert len(buf) == e - s
        return buf

    def close(self) -> None:
        self.fp.close()


def write_safetensors_streaming(out_path: Path, entries: list[tuple[str, str, list[int], callable]]) -> str:
    """
    entries: [(name, dtype, shape, write_fn(out_fp) -> int_bytes_written), ...]
    Computes exact offsets from dtype*prod(shape), writes 8-byte aligned JSON header, streams payloads,
    and returns SHA-256 hex digest.
    """
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I16": 2, "I32": 4, "U8": 1, "I8": 1, "F8_E4M3": 1}
    header: dict[str, dict] = {"__metadata__": {"format": "pt", "source": "ip578-s125-calibrated-mtp"}}
    offset = 0
    expected_sizes = []
    for name, dtype, shape, _ in entries:
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * dtype_bytes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        expected_sizes.append(nbytes)

    hdr_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_raw) % 8)) % 8
    hdr_raw += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with out_path.open("wb") as out:
        prefix = struct.pack("<Q", len(hdr_raw)) + hdr_raw
        out.write(prefix)
        h.update(prefix)
        for (name, _, _, writer), exp_sz in zip(entries, expected_sizes):
            written = writer(out, h)
            if written != exp_sz:
                raise RuntimeError(f"Tensor {name} wrote {written} bytes, expected {exp_sz}")
    return h.hexdigest()


def cmd_pack_hf(s125_path: Path, consolidated_dir: Path, out_file: Path) -> None:
    s125 = SafetensorReader(s125_path)
    idx_path = consolidated_dir / "consolidated.safetensors.index.json"
    with idx_path.open("r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    needed_shards = sorted({wm[k] for k in wm if k.startswith("mtp")})
    readers = {sh: SafetensorReader(consolidated_dir / sh) for sh in needed_shards}

    try:
        entries = []

        # 1. 18 calibrated s125 tensors
        for src_k, dst_k in sorted(S125_TO_HF.items(), key=lambda x: x[1]):
            assert s125.has(src_k), f"Missing {src_k} in {s125_path}"
            inf = s125.info(src_k)
            def _make_s125_writer(k=src_k):
                def _w(out, h):
                    b = s125.read_bytes(k)
                    out.write(b)
                    h.update(b)
                    return len(b)
                return _w
            entries.append((dst_k, inf["dtype"], inf["shape"], _make_s125_writer()))

        # 2. 7 DSA indexer tensors from consolidated shards
        for src_k, dst_k in sorted(CONSOLIDATED_INDEXER_TO_HF.items(), key=lambda x: x[1]):
            rdr = readers[wm[src_k]]
            inf = rdr.info(src_k)
            def _make_idx_writer(r=rdr, k=src_k):
                def _w(out, h):
                    b = r.read_bytes(k)
                    out.write(b)
                    h.update(b)
                    return len(b)
                return _w
            entries.append((dst_k, inf["dtype"], inf["shape"], _make_idx_writer()))

        # 3. 4 stacked 3D MXFP4 expert tensors [512, rows, cols]
        expert_specs = [
            ("w1.weight", "mtp.layers.0.ffn.experts_w1_weight", [512, 4096, 384]),
            ("w1.weight_scale", "mtp.layers.0.ffn.experts_w1_scale", [512, 4096, 24]),
            ("w2.weight", "mtp.layers.0.ffn.experts_w2_weight", [512, 768, 2048]),
            ("w2.weight_scale", "mtp.layers.0.ffn.experts_w2_scale", [512, 768, 128]),
        ]
        for suffix, dst_k, shape3d in expert_specs:
            def _make_stack_writer(suf=suffix, sh3=shape3d):
                def _w(out, h):
                    total = 0
                    for e in range(512):
                        ck = f"mtp_layers.0.experts.{e}.{suf}"
                        rdr = readers[wm[ck]]
                        inf = rdr.info(ck)
                        assert inf["dtype"] == "U8" and inf["shape"] == sh3[1:], f"Bad shape on {ck}: {inf}"
                        b = rdr.read_bytes(ck)
                        out.write(b)
                        h.update(b)
                        total += len(b)
                    return total
                return _w
            entries.append((dst_k, "U8", shape3d, _make_stack_writer()))

        entries.sort(key=lambda x: x[0])
        digest = write_safetensors_streaming(out_file, entries)
        sz = out_file.stat().st_size
        print(json.dumps({
            "out_file": str(out_file),
            "num_tensors": len(entries),
            "size_bytes": sz,
            "size_gib": round(sz / (1024 ** 3), 4),
            "sha256": digest,
        }, indent=2))
    finally:
        s125.close()
        for r in readers.values():
            r.close()


def cmd_attach_hf(hf_dir: Path, mtp_shard_src: Path, mtp_depth: int = 3) -> None:
    shard_name = "model-00015-mtp-s125.safetensors"
    dst_shard = hf_dir / shard_name
    if mtp_shard_src.resolve() != dst_shard.resolve():
        shutil.copy2(mtp_shard_src, dst_shard)

    rdr = SafetensorReader(dst_shard)
    mtp_keys = sorted(k for k in rdr.header if k != "__metadata__")
    rdr.close()

    idx_path = hf_dir / "model.safetensors.index.json"
    with idx_path.open("r", encoding="utf-8") as f:
        idx = json.load(f)
    wm = idx["weight_map"]
    # Remove any old mtp.* keys first
    for k in [k for k in wm if k.startswith("mtp.")]:
        del wm[k]
    for k in mtp_keys:
        wm[k] = shard_name
    with idx_path.open("w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2, sort_keys=True)

    cfg_path = hf_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.setdefault("text_config", {})
    tc.update({
        "mtp_num_hidden_layers": 1,
        "mtp_depth": mtp_depth,
        "mtp_is_moe": True,
        "mtp_shortcut_moe": True,
        "mtp_norm_strategy": "megatron",
        "mtp_dsa_topk": 2048,
        "mtp_dsa_n_heads": 4,
        "mtp_dsa_head_dim": 128,
        "mtp_dsa_norm_eps": 1e-6,
    })
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"Attached {len(mtp_keys)} calibrated s125 MTP tensors ({shard_name}) into {hf_dir}")


def cmd_restore_s125_bf16(exl3_dir: Path, s125_path: Path) -> None:
    """
    Write `mtp-s125-bf16-overlay.safetensors` containing the 18 exact calibrated s125 BF16/F32
    tensors (mapped to HF `mtp.*` names) into `exl3_dir` and repoint `model.safetensors.index.json`
    away from the quantized `.trellis/.suh/.svh/.mul1` keys for those 9 calibrated dense projections
    (leaving the 512 EXL3-quantized MTP routed experts untouched!).
    """
    s125 = SafetensorReader(s125_path)
    overlay_name = "mtp-s125-bf16-overlay.safetensors"
    overlay_path = exl3_dir / overlay_name

    try:
        entries = []
        for src_k, dst_k in sorted(S125_TO_HF.items(), key=lambda x: x[1]):
            inf = s125.info(src_k)
            def _mw(k=src_k):
                def _w(out, h):
                    b = s125.read_bytes(k)
                    out.write(b)
                    h.update(b)
                    return len(b)
                return _w
            entries.append((dst_k, inf["dtype"], inf["shape"], _mw()))
        digest = write_safetensors_streaming(overlay_path, entries)
    finally:
        s125.close()

    idx_path = exl3_dir / "model.safetensors.index.json"
    backup_idx = exl3_dir / "model.safetensors.index.quant_mtp.json"
    if not backup_idx.exists():
        shutil.copy2(idx_path, backup_idx)
    with idx_path.open("r", encoding="utf-8") as f:
        idx = json.load(f)
    wm = idx["weight_map"]

    removed = []
    for pfx in S125_LINEAR_PREFIXES:
        for suf in (".trellis", ".suh", ".svh", ".su", ".sv", ".mul1", ".mcg", ".3inst", ".out_scales"):
            k = pfx + suf
            if k in wm:
                removed.append(k)
                del wm[k]
    for _, dst_k in S125_TO_HF.items():
        wm[dst_k] = overlay_name

    with idx_path.open("w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2, sort_keys=True)
    fix_hf_config_bits(exl3_dir)
    print(json.dumps({
        "exl3_dir": str(exl3_dir),
        "overlay": overlay_name,
        "sha256": digest,
        "removed_quantized_mtp_keys": len(removed),
        "restored_bf16_s125_tensors": len(S125_TO_HF),
    }, indent=2))


def fix_hf_config_bits(exl3_dir: Path, exact_bpw: float | None = None) -> dict:
    """
    Coerce `config.json["quantization_config"]["bits"]` to a JSON integer so Hugging Face Hub's
    static config parser does not emit `"quantization_config.bits" must be an int`, while preserving
    the exact achieved float bitwidth under `"bpw"`.
    """
    cfg_path = exl3_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict) and "bits" in qc:
        raw_bits = qc["bits"]
        bpw_val = round(float(exact_bpw if exact_bpw is not None else raw_bits), 4)
        int_bits = int(round(float(raw_bits)))
        # Rebuild quantization_config dict with `bits` (int) followed immediately by `bpw` (float)
        new_qc = {}
        for k, v in qc.items():
            if k == "bits":
                new_qc["bits"] = int_bits
                new_qc["bpw"] = bpw_val
            elif k == "bpw":
                continue
            else:
                new_qc[k] = v
        cfg["quantization_config"] = new_qc
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
            f.write("\n")
    return cfg.get("quantization_config", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack-hf")
    p_pack.add_argument("--s125", type=Path, required=True)
    p_pack.add_argument("--consolidated-dir", type=Path, required=True)
    p_pack.add_argument("--out", type=Path, required=True)

    p_att = sub.add_parser("attach-hf")
    p_att.add_argument("--hf-dir", type=Path, required=True)
    p_att.add_argument("--mtp-shard", type=Path, required=True)
    p_att.add_argument("--mtp-depth", type=int, default=3)

    p_res = sub.add_parser("restore-s125-bf16")
    p_res.add_argument("--exl3-dir", type=Path, required=True)
    p_res.add_argument("--s125", type=Path, required=True)

    p_fix = sub.add_parser("fix-hf-config")
    p_fix.add_argument("--exl3-dir", type=Path, required=True)
    p_fix.add_argument("--bpw", type=float, default=None)

    args = ap.parse_args()
    if args.cmd == "pack-hf":
        cmd_pack_hf(args.s125, args.consolidated_dir, args.out)
    elif args.cmd == "attach-hf":
        cmd_attach_hf(args.hf_dir, args.mtp_shard, args.mtp_depth)
    elif args.cmd == "restore-s125-bf16":
        cmd_restore_s125_bf16(args.exl3_dir, args.s125)
    elif args.cmd == "fix-hf-config":
        print(json.dumps(fix_hf_config_bits(args.exl3_dir, args.bpw), indent=2))


if __name__ == "__main__":
    main()
