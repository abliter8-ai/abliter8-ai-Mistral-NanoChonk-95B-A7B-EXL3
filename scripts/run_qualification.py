#!/usr/bin/env python3
"""
IP-578 Stage 4 & Stage 5 Complete Qualification Suite:
  1. Ensures `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` controls (`sc_3.12bpw` & `sc_2.12bpw`) are downloaded.
  2. Runs `eval/qbench.py` head-to-head against the unquantized `hf-base` reference (with BF16 noise floor) on:
       (a) In-domain held-out `eval_trace.json` (reasoning, coding, multilingual EN/ZH/FR, 30% tool calls)
       (b) Out-of-domain `wiki2` (`20 x 2048` = 40,960 tokens)
     comparing:
       - `hf-base` (unquantized reference + self-noise floor)
       - `IP-578 Tier 1 (3.02 bpw)` vs `turboderp sc_3.12bpw`
       - `IP-578 Tier 2 (2.18 bpw)` vs `turboderp sc_2.12bpw`
  3. Runs Stage 4 Dual Drafter A/B & Greedy Parity (`Plain` vs `s125 MTP [BF16 overlay vs quantized]` vs `DFlash2`)
     in BOTH **TensorFold CUDA** (`tf-nemochonk-cuda-check`) and **ExLlamaV3** (`model_init.init` + `Generator`).
  4. Runs Stage 5 Consumer VRAM Cap Qualification on **Tier 2** under:
       - Full VRAM (all experts resident)
       - **24 GiB VRAM cap (RTX 3090 target)** (`TF_NEMOCHONK_VRAM_CAP_GIB=24` in TensorFold + `-gs 24 -mcs 96 -mcpa` in ExLlamaV3)
       - **16 GiB VRAM cap (RTX 5060 Ti 16 GB target)** (`TF_NEMOCHONK_VRAM_CAP_GIB=16` in TensorFold + `-gs 16 -mcs 288 -mcpa` in ExLlamaV3)
  5. Runs functional 15-scenario tool-calling + coding/reasoning verification at recommended sampling (`temp=1.0, top_p=1.0, min_p=0.005`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def ensure_control(repo_id: str, rev: str, dst: Path) -> None:
    idx_file = dst / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text()).get("weight_map", {})
        if wmap and all((dst / fn).exists() for fn in set(wmap.values())):
            print(f"Control {rev} already complete at {dst}", flush=True)
            return
    print(f"Downloading {repo_id} @ {rev} -> {dst}...", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, revision=rev, local_dir=str(dst))


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, log_file: Path | None = None) -> tuple[int, str]:
    t0 = time.time()
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, env=env, text=True, capture_output=True)
    dt = time.time() - t0
    out = (r.stdout or "") + ("\nSTDERR:\n" + r.stderr if r.stderr else "")
    if log_file is not None:
        log_file.write_text(out)
    print(f"  -> rc={r.returncode} in {dt:.1f}s", flush=True)
    return r.returncode, out


def make_quant_mtp_view(exl3_dir: Path, view_dir: Path) -> Path | None:
    q_idx = exl3_dir / "model.safetensors.index.quant_mtp.json"
    if not q_idx.exists():
        return None
    if view_dir.exists():
        shutil.rmtree(view_dir)
    view_dir.mkdir(parents=True)
    for item in exl3_dir.iterdir():
        if item.name in ("model.safetensors.index.json", "model.safetensors.index.quant_mtp.json", "mtp-s125-bf16-overlay.safetensors"):
            continue
        if item.is_file():
            os.link(item, view_dir / item.name)
    shutil.copy2(q_idx, view_dir / "model.safetensors.index.json")
    return view_dir


def run_qbench_suite(w: Path, results_dir: Path) -> None:
    import yaml

    exl3_repo = w / "exllamav3"
    cache_dir = w / "qbench_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    common_models = [
        {"label": "HF-Base (MXFP4/BF16)", "group": "reference", "engine": "exllamav3", "source": str(w / "hf-base")},
        {"label": "IP-578 Tier 1 (3.02 bpw)", "group": "IP-578", "engine": "exllamav3", "source": str(w / "out_tier1")},
        {"label": "turboderp sc_3.12bpw", "group": "turboderp", "engine": "exllamav3", "source": str(w / "controls" / "sc_3.12bpw")},
        {"label": "IP-578 Tier 2 (2.18 bpw)", "group": "IP-578", "engine": "exllamav3", "source": str(w / "out_tier2")},
        {"label": "turboderp sc_2.12bpw", "group": "turboderp", "engine": "exllamav3", "source": str(w / "controls" / "sc_2.12bpw")},
    ]

    proj_indomain = {
        "title": "NemoChonk-Nano-95B-A7B — Held-Out In-Domain + Tool Calls",
        "reference_quant": "mxfp4",
        "test_trace": str(w / "traces" / "eval_trace.json"),
        "logit_cache": {"dir": str(cache_dir), "max_size_gb": 120},
        "models": common_models,
        "output": {"results": str(results_dir / "qbench_indomain.json")},
    }
    p_in_yml = results_dir / "qbench_indomain.yaml"
    p_in_yml.write_text(yaml.safe_dump(proj_indomain, sort_keys=False))

    proj_wiki2 = {
        "title": "NemoChonk-Nano-95B-A7B — Out-of-Domain WikiText-2",
        "reference_quant": "mxfp4",
        "test_data": {"source": "wiki2", "rows": 20, "length": 2048, "stride": 2048},
        "tokenizer": {"source": str(w / "hf-base"), "template": False},
        "logit_cache": {"dir": str(cache_dir), "max_size_gb": 120},
        "models": common_models,
        "output": {"results": str(results_dir / "qbench_wiki2.json")},
    }
    p_w2_yml = results_dir / "qbench_wiki2.yaml"
    p_w2_yml.write_text(yaml.safe_dump(proj_wiki2, sort_keys=False))

    # Run both module-streamed qbench suites IN PARALLEL on dedicated GPUs!
    q_gpus = os.environ.get("IP578_QBENCH_GPUS", "0,1").split(",")
    env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": q_gpus[0], "PYTHONUNBUFFERED": "1"}
    env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": q_gpus[1], "PYTHONUNBUFFERED": "1"}
    with open(results_dir / "qbench_indomain.log", "w") as f0, open(results_dir / "qbench_wiki2.log", "w") as f1:
        p0 = subprocess.Popen([sys.executable, "-u", str(exl3_repo / "eval" / "qbench.py"), str(p_in_yml)], env=env0, stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen([sys.executable, "-u", str(exl3_repo / "eval" / "qbench.py"), str(p_w2_yml)], env=env1, stdout=f1, stderr=subprocess.STDOUT)
        rc0 = p0.wait()
        rc1 = p1.wait()
    assert rc0 == 0, f"qbench_indomain failed (rc={rc0}); inspect {results_dir / 'qbench_indomain.log'}"
    assert rc1 == 0, f"qbench_wiki2 failed (rc={rc1}); inspect {results_dir / 'qbench_wiki2.log'}"


def exl3_single_worker(payload_json: str) -> None:
    """Runs inside an isolated subprocess (CUDA_VISIBLE_DEVICES=0) so VRAM & CPU MoE workers clean up 100% between configs."""
    spec = json.loads(payload_json)
    w = Path(spec["workspace"])
    sys.path.insert(0, str(w / "exllamav3"))
    import torch
    from exllamav3 import Generator, Job, model_init
    from exllamav3.generator.sampler import ComboSampler, GreedySampler

    parser = argparse.ArgumentParser()
    model_init.add_args(parser, cache=True, add_draft_model_args=True, default_autosplit_max_batch_size=8)
    cli = ["-m", spec["model_dir"], "-cs", "32768", "-gs", spec.get("gpu_split", "90")]
    if spec.get("use_mtp"):
        cli.append("--mtp")
    elif spec.get("draft_dir"):
        cli.extend(["-dm", spec["draft_dir"]])
    if spec.get("moe_cpu_split", 0) > 0:
        cli.extend(["-mcs", str(spec["moe_cpu_split"]), "-mcpa"])
    if spec.get("draft_moe_cpu_split", 0) > 0:
        cli.extend(["-dmcs", str(spec["draft_moe_cpu_split"])])

    args = parser.parse_args(cli)
    torch.cuda.reset_peak_memory_stats(0)
    model, cfg, cache, tok, draft_model, draft_cfg, draft_cache = model_init.init(args, quiet=True)
    vram_loaded_gib = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3)
    vram_reserved_gib = round(torch.cuda.memory_reserved(0) / (1024 ** 3), 3)

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        draft_model=draft_model,
        draft_cache=draft_cache,
    )

    prompts = [
        ("reasoning", [{"role": "user", "content": "Prove that log_2(3) is irrational, then generalize to log_a(b) for integers a, b > 1."}]),
        ("coding", [{"role": "user", "content": "Write a thread-safe O(1) LRU cache in Python from scratch using a doubly linked list and dictionary, including edge-case tests."}]),
        ("multilingual", [{"role": "user", "content": "Expliquez en détail comment fonctionne un vaccin à ARNm, de l'injection jusqu'à la mémoire immunitaire."}]),
        ("tools", [{"role": "user", "content": "Look up the current weather in Tokyo and Paris, convert both temperatures to Fahrenheit, and compare them."}], [
            {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        ]),
    ]

    per_prompt = []
    tot_tok = 0
    tot_sec = 0.0
    tot_acc = 0
    tot_draft = 0
    has_drafter = bool(spec.get("use_mtp") or spec.get("draft_dir"))

    for item in prompts:
        pname, msgs = item[0], item[1]
        tools = item[2] if len(item) > 2 else None
        ids = tok.hf_chat_template(msgs, add_generation_prompt=True, tools=tools)
        job = Job(
            input_ids=ids,
            max_new_tokens=256,
            stop_conditions=cfg.eos_token_id_list,
            sampler=GreedySampler(),
        )
        gen.enqueue(job)
        out_ids: list[int] = []
        res_last = None
        while gen.num_remaining_jobs():
            for res in gen.iterate():
                if res["stage"] == "streaming":
                    if "token_ids" in res:
                        out_ids.extend(res["token_ids"][0].tolist())
                    if res.get("eos"):
                        res_last = res
        nt = res_last["new_tokens"]
        tg = res_last["time_generate"]
        dacc = res_last.get("accepted_draft_tokens", 0)
        dtot = res_last.get("total_draft_tokens", 0)
        rds = (nt - dacc) if has_drafter else nt
        tot_tok += nt
        tot_sec += tg
        tot_acc += dacc
        tot_draft += dtot
        per_prompt.append({
            "prompt": pname,
            "tokens": nt,
            "tps": round(nt / max(tg, 1e-6), 2),
            "accepted_draft_tokens": dacc,
            "total_draft_tokens": dtot,
            "tok_per_round": round(nt / max(rds, 1), 2),
            "first_64_ids": out_ids[:64],
        })

    # Optional 15-scenario functional tool-calling & coding verification at temp=1.0, top_p=1.0, min_p=0.005
    func_report = None
    if spec.get("run_functional_15"):
        tool_defs = [
            {"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "query_sql", "description": "Execute a read-only SQL query", "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
            {"type": "function", "function": {"name": "create_ticket", "description": "Create an issue tracker ticket", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["title", "priority"]}}},
            {"type": "function", "function": {"name": "convert_currency", "description": "Convert amount between currencies", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_ccy": {"type": "string"}, "to_ccy": {"type": "string"}}, "required": ["amount", "from_ccy", "to_ccy"]}}},
        ]
        scenarios = [
            ("tool_weather_tokyo", [{"role": "user", "content": "Check the weather in Tokyo in celsius."}], tool_defs, "get_weather"),
            ("tool_weather_dual", [{"role": "user", "content": "What is the weather in Berlin and Madrid?"}], tool_defs, "get_weather"),
            ("tool_sql_top_users", [{"role": "user", "content": "Run a SQL query to find the top 5 orders by total_usd from table orders."}], tool_defs, "query_sql"),
            ("tool_sql_daily_rev", [{"role": "user", "content": "Query the database for daily revenue grouped by day from invoices."}], tool_defs, "query_sql"),
            ("tool_ticket_high", [{"role": "user", "content": "Open a high priority ticket titled 'CUDA OOM on batch 64'."}], tool_defs, "create_ticket"),
            ("tool_ticket_low", [{"role": "user", "content": "File a low priority ticket for updating the README badges."}], tool_defs, "create_ticket"),
            ("tool_fx_eur_usd", [{"role": "user", "content": "Convert 1250.50 EUR to USD."}], tool_defs, "convert_currency"),
            ("tool_fx_jpy_gbp", [{"role": "user", "content": "How much is 50000 JPY in GBP?"}], tool_defs, "convert_currency"),
            ("code_binary_search", [{"role": "user", "content": "Write a Python function `lower_bound(arr, target)` without imports and include 3 assertions."}], None, "def lower_bound"),
            ("code_toposort", [{"role": "user", "content": "Implement Kahn's topological sort in Python returning a cycle error if a cycle exists."}], None, "def "),
            ("math_mod_arith", [{"role": "user", "content": "Compute 7^2026 mod 13 step by step using Fermat's Little Theorem and state the final integer."}], None, "12"),
            ("math_derivative", [{"role": "user", "content": "Differentiate f(x) = x^x for x > 0 and simplify."}], None, "ln"),
            ("multilingual_de", [{"role": "user", "content": "Erkläre kurz den Unterschied zwischen TCP und UDP in drei klaren Punkten."}], None, "UDP"),
            ("multilingual_zh", [{"role": "user", "content": "请用中文简要解释什么是混合专家模型（MoE）以及它的主要优势。"}], None, "专家"),
            ("json_schema_extract", [{"role": "user", "content": "Return ONLY valid JSON with keys `host`, `port` (integer), and `tls` (boolean) for `https://api.example.com:8443`."}], None, "8443"),
        ]
        passed = 0
        details = []
        sampler = ComboSampler(temperature=1.0, top_p=1.0, min_p=0.005)
        for sname, msgs, tdefs, must_contain in scenarios:
            ids = tok.hf_chat_template(msgs, add_generation_prompt=True, tools=tdefs)
            job = Job(input_ids=ids, max_new_tokens=384, stop_conditions=cfg.eos_token_id_list, sampler=sampler)
            gen.enqueue(job)
            chunks: list[str] = []
            out_toks: list[int] = []
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    if res["stage"] == "streaming":
                        if "token_ids" in res:
                            out_toks.extend(res["token_ids"][0].tolist())
                        if "text" in res:
                            chunks.append(res["text"])
            raw_txt = tok.decode(torch.tensor([out_toks], dtype=torch.long), decode_special_tokens=True)[0]
            ok = (must_contain in raw_txt)
            if tdefs is not None:
                ok = ok and ("{" in raw_txt and "}" in raw_txt)
            passed += int(ok)
            details.append({"scenario": sname, "passed": ok, "expected_marker": must_contain, "sample_tail": raw_txt[-220:]})
        func_report = {"passed": passed, "total": len(scenarios), "details": details}

    # Optional 10-problem executable coding benchmark (LiveCodeBench-style unit-tested Python problems)
    code10_report = None
    if spec.get("run_functional_15"):
        import re
        code_problems = [
            ("longest_valid_parens", "Write a Python function `longest_valid_parens(s: str) -> int` returning the length of the longest valid (well-formed) parentheses substring. Output ONLY Python code inside ```python ... ```.",
             "assert longest_valid_parens('(()') == 2\nassert longest_valid_parens(')()())') == 4\nassert longest_valid_parens('') == 0\nassert longest_valid_parens('()(())') == 6"),
            ("trapping_rain_water", "Write a Python function `trap(height: list[int]) -> int` computing how much water can be trapped after raining. Output ONLY Python code inside ```python ... ```.",
             "assert trap([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap([4,2,0,3,2,5]) == 9\nassert trap([]) == 0"),
            ("edit_distance", "Write a Python function `min_distance(word1: str, word2: str) -> int` returning the Levenshtein edit distance. Output ONLY Python code inside ```python ... ```.",
             "assert min_distance('horse', 'ros') == 3\nassert min_distance('intention', 'execution') == 5\nassert min_distance('', 'abc') == 3"),
            ("merge_intervals", "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging all overlapping intervals sorted by start. Output ONLY Python code inside ```python ... ```.",
             "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]"),
            ("kth_smallest_bst_inorder", "Write a Python function `subarray_sum(nums: list[int], k: int) -> int` returning the total number of contiguous subarrays whose sum equals `k`. Output ONLY Python code inside ```python ... ```.",
             "assert subarray_sum([1,1,1], 2) == 2\nassert subarray_sum([1,2,3], 3) == 2\nassert subarray_sum([1,-1,0], 0) == 3"),
            ("coin_change", "Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest coins needed to make `amount`, or `-1` if impossible. Output ONLY Python code inside ```python ... ```.",
             "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0"),
            ("word_break", "Write a Python function `word_break(s: str, word_dict: list[str]) -> bool` returning True iff `s` can be segmented into space-separated dictionary words. Output ONLY Python code inside ```python ... ```.",
             "assert word_break('leetcode', ['leet','code']) is True\nassert word_break('catsandog', ['cats','dog','sand','and','cat']) is False"),
            ("course_schedule", "Write a Python function `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` returning True iff all courses can be finished (no cycle). Output ONLY Python code inside ```python ... ```.",
             "assert can_finish(2, [[1,0]]) is True\nassert can_finish(2, [[1,0],[0,1]]) is False\nassert can_finish(4, [[1,0],[2,1],[3,2]]) is True"),
            ("median_two_sorted", "Write a Python function `find_median_sorted_arrays(nums1: list[int], nums2: list[int]) -> float` returning the median of two sorted arrays in O(log(min(m,n))). Output ONLY Python code inside ```python ... ```.",
             "assert find_median_sorted_arrays([1,3], [2]) == 2.0\nassert find_median_sorted_arrays([1,2], [3,4]) == 2.5"),
            ("max_sliding_window", "Write a Python function `max_sliding_window(nums: list[int], k: int) -> list[int]` returning the max of each sliding window of size `k` in O(n). Output ONLY Python code inside ```python ... ```.",
             "assert max_sliding_window([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\nassert max_sliding_window([1], 1) == [1]"),
        ]
        c_passed = 0
        c_details = []
        for cname, cprompt, ctests in code_problems:
            ids = tok.hf_chat_template([{"role": "user", "content": cprompt}], add_generation_prompt=True)
            job = Job(input_ids=ids, max_new_tokens=640, stop_conditions=cfg.eos_token_id_list, sampler=GreedySampler())
            gen.enqueue(job)
            out_toks = []
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    if res["stage"] == "streaming" and "token_ids" in res:
                        out_toks.extend(res["token_ids"][0].tolist())
            txt = tok.decode(torch.tensor([out_toks], dtype=torch.long), decode_special_tokens=False)[0]
            if "</think>" in txt:
                txt = txt.split("</think>", 1)[1]
            m = re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.S)
            code_src = m[-1] if m else txt
            tr = subprocess.run([sys.executable, "-c", code_src + "\n\n" + ctests], capture_output=True, text=True, timeout=8)
            ok = (tr.returncode == 0)
            c_passed += int(ok)
            c_details.append({"problem": cname, "passed": ok, "err": tr.stderr[-160:] if not ok else ""})
        code10_report = {"passed": c_passed, "total": len(code_problems), "details": c_details}

    # Optional c=1,2,4,8 batched concurrency prefill & decode throughput sweep (on plain decode)
    concurrency_report = None
    if spec.get("run_concurrency") and not has_drafter:
        conc_prompts = [
            f"Explain {topic} in rigorous technical detail with worked numerical examples and clear section headers."
            for topic in (
                "transformer key-value cache quantization and Hadamard rotation",
                "distributed Raft consensus leader election and log compaction",
                "B-tree versus LSM-tree write amplification in NVMe storage engines",
                "Lock-free ring buffers and memory ordering semantics on ARM64 and x86_64",
                "Automatic differentiation and reverse-mode Jacobian-vector products",
                "Zero-knowledge succinct non-interactive arguments of knowledge",
                "TCP congestion control from Cubic to BBRv3 on high-BDP links",
                "Compiler register allocation via graph coloring versus linear scan",
            )
        ]
        conc_res = {}
        for c_lvl in (1, 2, 4, 8):
            t0 = time.time()
            for bi in range(c_lvl):
                # Repeat prompt text ~6x so each stream prefills ~512+ tokens cleanly without prefix sharing
                p_txt = f"[Stream {bi}] " + (" ".join([conc_prompts[bi]] * 12))
                ids = tok.hf_chat_template([{"role": "user", "content": p_txt}], add_generation_prompt=True)
                gen.enqueue(Job(input_ids=ids, max_new_tokens=128, stop_conditions=cfg.eos_token_id_list, sampler=GreedySampler()))
            in_toks = 0
            out_toks_sum = 0
            pf_times = []
            gen_times = []
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    if res["stage"] == "streaming" and res.get("eos"):
                        in_toks += res.get("prompt_tokens", 0)
                        out_toks_sum += res["new_tokens"]
                        pf_times.append(res.get("time_prefill", 0.0))
                        gen_times.append(res.get("time_generate", 0.0))
            wall = time.time() - t0
            pf_wall = max(pf_times) if pf_times else 1e-6
            gen_wall = max(wall - pf_wall, max(gen_times) if gen_times else 1e-6)
            conc_res[f"c{c_lvl}"] = {
                "prompt_tokens": in_toks,
                "gen_tokens": out_toks_sum,
                "agg_prefill_tps": round(in_toks / max(pf_wall, 1e-6), 2),
                "agg_decode_tps": round(out_toks_sum / max(gen_wall, 1e-6), 2),
                "wall_sec": round(wall, 3),
            }
        concurrency_report = conc_res

    peak_gib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    tot_rounds = (tot_tok - tot_acc) if has_drafter else tot_tok
    result = {
        "label": spec["label"],
        "vram_loaded_gib": vram_loaded_gib,
        "vram_reserved_gib": vram_reserved_gib,
        "vram_peak_gib": peak_gib,
        "mean_tps": round(tot_tok / max(tot_sec, 1e-6), 2),
        "mean_tok_per_round": round(tot_tok / max(tot_rounds, 1), 2),
        "accepted_draft_tokens": tot_acc,
        "total_draft_tokens": tot_draft,
        "prompts": per_prompt,
        "functional_15": func_report,
        "code_bench_10": code10_report,
        "concurrency_c1_8": concurrency_report,
    }
    Path(spec["out_file"]).write_text(json.dumps(result, indent=2))


def run_exllamav3_drafter_and_vram_bench(w: Path, results_dir: Path) -> dict:
    import concurrent.futures
    import queue

    gpu_list = [g.strip() for g in os.environ.get("IP578_EXL3_GPUS", os.environ.get("IP578_EXL3_GPU", "1")).split(",") if g.strip()]
    gpu_q: queue.Queue[str] = queue.Queue()
    for g in gpu_list:
        gpu_q.put(g)

    def invoke_worker(label: str, model_dir: Path, use_mtp: bool = False, draft_dir: Path | None = None,
                      gpu_split: str = "90", moe_cpu_split: int = 0, draft_moe_cpu_split: int = 0,
                      run_functional_15: bool = False, run_concurrency: bool = False) -> tuple[str, dict]:
        out_f = results_dir / f"_exl3_{label}.json"
        if out_f.exists():
            return label, json.loads(out_f.read_text())
        target_gpu = gpu_q.get()
        try:
            spec = {
                "workspace": str(w),
                "label": label,
                "model_dir": str(model_dir),
                "use_mtp": use_mtp,
                "draft_dir": str(draft_dir) if draft_dir else None,
                "gpu_split": gpu_split,
                "moe_cpu_split": moe_cpu_split,
                "draft_moe_cpu_split": draft_moe_cpu_split,
                "run_functional_15": run_functional_15,
                "run_concurrency": run_concurrency,
                "out_file": str(out_f),
            }
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": target_gpu, "PYTHONUNBUFFERED": "1"}
            rc, _ = run_cmd(
                [sys.executable, str(Path(__file__).resolve()), "--mode", "worker", "--worker-spec", json.dumps(spec)],
                env=env,
                log_file=results_dir / f"exl3_{label}.log",
            )
            assert rc == 0 and out_f.exists(), f"ExLlamaV3 worker {label} failed on GPU {target_gpu} (rc={rc}); check {results_dir / f'exl3_{label}.log'}"
            return label, json.loads(out_f.read_text())
        finally:
            gpu_q.put(target_gpu)

    qview1 = make_quant_mtp_view(w / "out_tier1", w / "out_tier1_qmtp_view")
    qview2 = make_quant_mtp_view(w / "out_tier2", w / "out_tier2_qmtp_view")
    df2_8b = w / "out_dflash2_8b"

    jobs: list[dict] = [
        {"label": "tier1_plain", "model_dir": w / "out_tier1", "run_concurrency": True},
        {"label": "tier1_mtp_s125_bf16", "model_dir": w / "out_tier1", "use_mtp": True, "run_functional_15": True},
        {"label": "tier1_dflash2", "model_dir": w / "out_tier1", "draft_dir": w / "dflash2"},
        {"label": "tier2_plain", "model_dir": w / "out_tier2", "run_concurrency": True},
        {"label": "tier2_mtp_s125_bf16", "model_dir": w / "out_tier2", "use_mtp": True, "run_functional_15": True},
        {"label": "tier2_dflash2", "model_dir": w / "out_tier2", "draft_dir": w / "dflash2"},
        {"label": "turboderp_3.12_plain", "model_dir": w / "controls" / "sc_3.12bpw", "run_functional_15": True, "run_concurrency": True},
        {"label": "turboderp_2.12_plain", "model_dir": w / "controls" / "sc_2.12bpw", "run_functional_15": True, "run_concurrency": True},
        {"label": "tier2_24gb_rtx3090_plain", "model_dir": w / "out_tier2", "gpu_split": "24", "moe_cpu_split": 96},
        {"label": "tier2_24gb_rtx3090_mtp", "model_dir": w / "out_tier2", "use_mtp": True, "gpu_split": "24", "moe_cpu_split": 128},
        {"label": "tier2_24gb_rtx3090_dflash2", "model_dir": w / "out_tier2", "draft_dir": w / "dflash2", "gpu_split": "24", "moe_cpu_split": 144},
        {"label": "tier2_16gb_plain", "model_dir": w / "out_tier2", "gpu_split": "16", "moe_cpu_split": 288},
    ]
    if df2_8b.exists():
        jobs.extend([
            {"label": "tier1_dflash2_8bit", "model_dir": w / "out_tier1", "draft_dir": df2_8b},
            {"label": "tier2_dflash2_8bit", "model_dir": w / "out_tier2", "draft_dir": df2_8b},
            {"label": "tier2_24gb_rtx3090_dflash2_8bit", "model_dir": w / "out_tier2", "draft_dir": df2_8b, "gpu_split": "24", "moe_cpu_split": 112},
        ])
    if qview1 is not None:
        jobs.append({"label": "tier1_mtp_quantized", "model_dir": qview1, "use_mtp": True})
    if qview2 is not None:
        jobs.append({"label": "tier2_mtp_quantized", "model_dir": qview2, "use_mtp": True})

    out: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_list)) as pool:
        futs = [pool.submit(invoke_worker, **jb) for jb in jobs]
        for fut in concurrent.futures.as_completed(futs):
            lbl, res = fut.result()
            out[lbl] = res

    for tier_name in ("tier1", "tier2"):
        p_plain = out[f"{tier_name}_plain"]
        for cand in (f"{tier_name}_mtp_s125_bf16", f"{tier_name}_dflash2", f"{tier_name}_dflash2_8bit", f"{tier_name}_mtp_quantized"):
            if cand in out:
                for pi in range(len(p_plain["prompts"])):
                    out[cand]["prompts"][pi]["greedy_exact_vs_plain"] = (
                        p_plain["prompts"][pi]["first_64_ids"] == out[cand]["prompts"][pi]["first_64_ids"]
                    )

    (results_dir / "exllamav3_bench.json").write_text(json.dumps(out, indent=2))
    return out


def run_tensorfold_bench(w: Path, results_dir: Path) -> None:
    tf_bin = w / "TensorFold" / "zig-out" / "bin" / "tf-nemochonk-cuda-check"
    if not tf_bin.exists():
        print("WARNING: tf-nemochonk-cuda-check not found!", flush=True)
        return
    base_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    cases = [
        ("tf_tier1_full", w / "out_tier1", w / "dflash2", {}),
        ("tf_tier2_full", w / "out_tier2", w / "dflash2", {}),
        ("tf_tier2_24gib_cap", w / "out_tier2", w / "dflash2", {"TF_NEMOCHONK_VRAM_CAP_GIB": "24"}),
        ("tf_tier2_16gib_cap", w / "out_tier2", w / "dflash2", {"TF_NEMOCHONK_VRAM_CAP_GIB": "16"}),
        ("tf_turboderp_3.12", w / "controls" / "sc_3.12bpw", w / "dflash2", {}),
        ("tf_turboderp_2.12", w / "controls" / "sc_2.12bpw", w / "dflash2", {}),
    ]
    for name, mdir, dfdir, extra_env in cases:
        rc, _ = run_cmd(
            [str(tf_bin), str(mdir), "-", "128", str(dfdir)],
            env={**base_env, **extra_env},
            log_file=results_dir / f"{name}.log",
        )
        if rc != 0:
            print(f"WARNING: {name} exited with {rc}; check {results_dir / f'{name}.log'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path("./work"))
    ap.add_argument("--mode", choices=("all", "controls", "qbench", "exl3-bench", "tf-bench", "worker"), default="all")
    ap.add_argument("--worker-spec", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "worker":
        assert args.worker_spec is not None
        exl3_single_worker(args.worker_spec)
        return

    w = args.workspace
    res_dir = w / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("all", "controls"):
        ensure_control("turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3", "sc_3.12bpw", w / "controls" / "sc_3.12bpw")
        ensure_control("turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3", "sc_2.12bpw", w / "controls" / "sc_2.12bpw")

    if args.mode in ("all", "tf-bench"):
        run_tensorfold_bench(w, res_dir)

    if args.mode in ("all", "exl3-bench"):
        run_exllamav3_drafter_and_vram_bench(w, res_dir)

    if args.mode in ("all", "qbench"):
        run_qbench_suite(w, res_dir)


if __name__ == "__main__":
    main()
