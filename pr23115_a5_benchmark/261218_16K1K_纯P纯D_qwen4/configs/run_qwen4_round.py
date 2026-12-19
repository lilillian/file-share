#!/usr/bin/env python3
"""Run one Qwen4 A5 PD benchmark round following qwen-a5-pipeline standards."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

MODEL_NAME = "Qwen4-35B-A3B-W4A8C8-PLE-MXFP8"
WEIGHT_PATH = "/mnt/share/weight/Qwen4-35B-A3B-W4A8C8-20261214"
HOST_IP = "195.121.25.9"
P_PORT = 8111
D_PORT = 8112
COORD_PORT = 8110

CASES = {
    "16k-1-pure-p": dict(input=16384, output=1, shared_percent=0, p_cache=False, ttft_limit_s=2.0, tpot_limit_ms=None, entry="P", scoring="total"),
    "128k-1-pure-p": dict(input=131072, output=1, shared_percent=0, p_cache=False, ttft_limit_s=15.0, tpot_limit_ms=None, entry="P", scoring="total"),
    "128k-1-single-prefix-pure-p": dict(input=131072, output=1, shared_percent=90, p_cache=True, ttft_limit_s=7.0, tpot_limit_ms=None, entry="P", scoring="total"),
    "16k-1k-pure-d": dict(input=16384, output=1024, shared_percent=100, p_cache=True, ttft_limit_s=None, tpot_limit_ms=20.0, entry="Coordinator", scoring="stable"),
    "128k-1k-pure-d": dict(input=131072, output=1024, shared_percent=100, p_cache=True, ttft_limit_s=None, tpot_limit_ms=20.0, entry="Coordinator", scoring="stable"),
    "128k-1k-single-prefix-1p1d": dict(input=131072, output=1024, shared_percent=90, p_cache=True, ttft_limit_s=7.0, tpot_limit_ms=20.0, entry="Coordinator", scoring="total"),
    "16k-1k-1p1d": dict(input=16384, output=1024, shared_percent=0, p_cache=False, ttft_limit_s=2.0, tpot_limit_ms=20.0, entry="Coordinator", scoring="total"),
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def number(value, unit=""):
    parts = str(value).strip().split()
    if unit:
        check(parts[1:] == [unit], f"Expected {unit}, got {value}")
    n = float(parts[0])
    check(math.isfinite(n) and n >= 0, f"Invalid measure {value}")
    return n


def check_services(cfg):
    opener = build_opener(ProxyHandler({}))
    ports = [P_PORT] if cfg["entry"] == "P" else [P_PORT, D_PORT, COORD_PORT]
    for port in ports:
        base = f"http://{HOST_IP}:{port}"
        with opener.open(base + "/v1/models", timeout=10) as res:
            data = json.load(res)
            ids = [m["id"] for m in data.get("data", [])]
            check(MODEL_NAME in ids, f"{base} missing model {MODEL_NAME}, got {ids}")
        if port == COORD_PORT:
            continue
        with opener.open(base + "/metrics", timeout=10) as res:
            body = res.read().decode("utf-8", errors="ignore").lower()
        values = set(re.findall(r'enable_prefix_caching="(true|false)"', body))
        expected = cfg["p_cache"] if port == P_PORT else False
        if values:
            check(values == {str(expected).lower()}, f"{base} prefix cache {values} != expected {expected}")


def build_dataset(root: Path, folder: Path, case: str, cfg: dict, n: int, stage: str, round_id: int):
    from transformers import AutoTokenizer

    gsm_path = root / "client" / "GSM8K.jsonl"
    check(gsm_path.is_file(), f"Missing {gsm_path}")
    gsm_sha = sha256_file(gsm_path)
    questions = []
    with gsm_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q = obj.get("question") or obj.get("prompt") or ""
            if q:
                questions.append(q.strip())
    check(len(questions) >= 100, f"Too few GSM8K questions: {len(questions)}")

    tok = AutoTokenizer.from_pretrained(WEIGHT_PATH, trust_remote_code=True)
    probe_text = "Solve the following math problem step by step: 2 + 2 = ?"
    raw_ids = tok.encode(probe_text, add_special_tokens=False)
    chat_ids = tok.apply_chat_template(
        [{"role": "user", "content": probe_text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if isinstance(chat_ids, dict) or hasattr(chat_ids, "input_ids"):
        chat_ids = chat_ids["input_ids"] if isinstance(chat_ids, dict) else chat_ids.input_ids
    template_offset = len(chat_ids) - len(raw_ids)
    input_len = cfg["input"]
    target_user_tokens = input_len - template_offset

    q_token_pool = [tok.encode(q + "\n\n", add_special_tokens=False) for q in questions]

    def sample_tokens(rng: random.Random, length: int) -> list[int]:
        idxs = list(range(len(q_token_pool)))
        buf = []
        while len(buf) < length:
            rng.shuffle(idxs)
            for i in idxs:
                buf.extend(q_token_pool[i])
                if len(buf) >= length:
                    break
        return buf[:length]

    def fit_prompt(token_ids: list[int], target_total: int, exact: bool = False) -> str:
        text = tok.decode(token_ids, skip_special_tokens=True)
        if not exact:
            return text
        for _ in range(3):
            cids = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(cids, dict) or hasattr(cids, "input_ids"):
                cids = cids["input_ids"] if isinstance(cids, dict) else cids.input_ids
            diff = len(cids) - target_total
            if abs(diff) <= 4:
                break
            cur_ids = tok.encode(text, add_special_tokens=False)
            if diff > 0:
                cur_ids = cur_ids[:-diff]
            else:
                cur_ids = cur_ids + q_token_pool[0][:(-diff)]
            text = tok.decode(cur_ids, skip_special_tokens=True)
        return text

    case_idx = list(CASES.keys()).index(case) + 1
    stage_idx = {"warmup": 1, "probe": 2, "formal": 3, "profile": 4}[stage]
    shared_pct = cfg["shared_percent"]
    shared_tokens = int(input_len * shared_pct / 100)

    prompts = []
    if shared_pct == 100:
        seed = 42000 + input_len
        rng = random.Random(seed)
        base_prompt = fit_prompt(sample_tokens(rng, target_user_tokens), input_len, exact=True)
        prompts = [base_prompt] * n
        unique = 1
    elif shared_pct == 90:
        prefix_seed = 90000 + input_len
        prng = random.Random(prefix_seed)
        prefix_ids = sample_tokens(prng, shared_tokens)
        prefix_text = tok.decode(prefix_ids, skip_special_tokens=True)
        prefix_actual_ids = tok.encode(prefix_text, add_special_tokens=False)
        suffix_target = max(16, target_user_tokens - len(prefix_actual_ids))
        seed = round_id * 100000 + case_idx * 1000 + stage_idx * 100
        for i in range(n):
            srng = random.Random(seed + i * 97 + 13)
            s_ids = sample_tokens(srng, suffix_target)
            s_text = tok.decode(s_ids, skip_special_tokens=True)
            prompts.append(prefix_text + "\n" + s_text)
        unique = len(set(prompts))
    else:
        seed = round_id * 100000 + case_idx * 1000 + stage_idx * 100
        for i in range(n):
            rrng = random.Random(seed + i * 97 + 7)
            p_text = fit_prompt(sample_tokens(rrng, target_user_tokens), input_len, exact=(i == 0))
            prompts.append(p_text)
        unique = len(set(prompts))

    # Verify first prompt length
    first_cids = tok.apply_chat_template(
        [{"role": "user", "content": prompts[0]}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if isinstance(first_cids, dict) or hasattr(first_cids, "input_ids"):
        first_cids = first_cids["input_ids"] if isinstance(first_cids, dict) else first_cids.input_ids

    data_dir = folder / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    test_file = data_dir / "test.jsonl"
    train_file = data_dir / "train.jsonl"
    with test_file.open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps({"question": p, "answer": "0"}, ensure_ascii=False) + "\n")
    train_file.write_text(json.dumps({"question": prompts[0], "answer": "0"}, ensure_ascii=False) + "\n", encoding="utf-8")

    source_meta = dict(
        source=str(gsm_path),
        sha256=gsm_sha,
        shared=shared_tokens,
        shared_percent=shared_pct,
        unique=unique,
        total=n,
        seed=seed,
        template_offset=template_offset,
        first_prompt_chat_tokens=len(first_cids),
    )
    (folder / "gsm8k-source.json").write_text(json.dumps(source_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return data_dir, source_meta


def write_aisbench_configs(folder: Path, data_dir: Path, case: str, cfg: dict, cc: int, rr: float, n: int):
    port = P_PORT if cfg["entry"] == "P" else COORD_PORT
    cfg_root = folder / "ais_configs"
    model_dir = cfg_root / "models" / "vllm_api"
    ds_dir = cfg_root / "datasets" / "gsm8k"
    model_dir.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = f"""from ais_bench.benchmark.models import VLLMCustomAPIChat

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="qwen4_api",
        path={WEIGHT_PATH!r},
        model={MODEL_NAME!r},
        stream=True,
        request_rate={rr!r},
        traffic_cfg=dict(burstiness=0),
        use_timestamp=False,
        retry=2,
        api_key="",
        host_ip={HOST_IP!r},
        host_port={port},
        url="",
        max_out_len={cfg['output']},
        batch_size={cc},
        trust_remote_code=True,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True,
            chat_template_kwargs=dict(enable_thinking=False),
            cache_salt={case!r},
        ),
    )
]
"""
    (model_dir / "qwen4_api.py").write_text(model_cfg, encoding="utf-8")

    ds_cfg = f"""from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.datasets import GSM8KDataset, gsm8k_postprocess, gsm8k_dataset_postprocess, Gsm8kEvaluator

gsm8k_reader_cfg = dict(input_columns=['question'], output_column='answer')

gsm8k_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template="{{question}}"),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer))

gsm8k_eval_cfg = dict(
    evaluator=dict(type=Gsm8kEvaluator),
    pred_role='BOT',
    pred_postprocessor=dict(type=gsm8k_postprocess),
    dataset_postprocessor=dict(type=gsm8k_dataset_postprocess))

gsm8k_datasets = [
    dict(
        abbr='gsm8k',
        type=GSM8KDataset,
        path={str(data_dir)!r},
        reader_cfg=gsm8k_reader_cfg,
        infer_cfg=gsm8k_infer_cfg,
        eval_cfg=gsm8k_eval_cfg)
]
"""
    (ds_dir / "qwen4_gsm8k.py").write_text(ds_cfg, encoding="utf-8")

    prep_meta = dict(
        model=MODEL_NAME,
        weight=WEIGHT_PATH,
        endpoint=f"http://{HOST_IP}:{port}",
        case=case,
        input_len=cfg["input"],
        output_len=cfg["output"],
        data_num=n,
        concurrency=cc,
        request_rate=rr,
        burstiness=0,
        enable_thinking=False,
        cache_salt=case,
        model_config=str(model_dir / "qwen4_api.py"),
        dataset_config=str(ds_dir / "qwen4_gsm8k.py"),
    )
    (folder / "prepared-benchmark.json").write_text(json.dumps(prep_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg_root


def run_cmd(cmd, cwd, env, log_path: Path):
    with log_path.open("w", encoding="utf-8") as f:
        f.write("CMD: " + json.dumps(cmd) + "\n")
        f.flush()
        subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def parse_metrics(csv_path: Path, stage: str):
    common = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    def field(key, unit=""):
        return number(common[key][stage], unit)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = {v["Performance Parameters"]: v for v in csv.DictReader(f) if v["Stage"] == stage}
    n = field("Total Requests")
    check(n > 0 and n.is_integer() and field("Success Requests") == n and field("Failed Requests") == 0,
          f"{stage} failed/incomplete: total={n} succ={field('Success Requests')} fail={field('Failed Requests')}")
    return field, rows, int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("case", choices=list(CASES.keys()))
    ap.add_argument("stage", choices=["warmup", "probe", "formal", "profile"])
    ap.add_argument("--cc", type=int, required=True)
    ap.add_argument("--rr", type=float, required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--requests", type=int, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    cfg = CASES[args.case]
    is_d = args.case.endswith("pure-d")
    warm = args.stage == "warmup"
    cc = args.cc
    rr = args.rr
    if warm:
        n = 16 if is_d else 2
        cc = min(n, cc)
        rr = 0.0
    else:
        n = args.requests if args.requests is not None else 4 * cc

    tag = f"{args.stage}-c{cc}-rr{rr:.6f}-round-{args.round}"
    folder = root / "tests" / args.case / tag
    check(not folder.exists(), f"Folder already exists: {folder}")

    check_services(cfg)
    folder.mkdir(parents=True, exist_ok=False)
    data_dir, src_meta = build_dataset(root, folder, args.case, cfg, n, args.stage, args.round)
    cfg_root = write_aisbench_configs(folder, data_dir, args.case, cfg, cc, rr, n)

    env = os.environ.copy()
    for k in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
        env.pop(k, None)
    env["PYTHONPATH"] = f"/vllm-workspace/vllm-ascend/benchmark:{env.get('PYTHONPATH', '')}"

    out_dir = folder / "outputs" / "default"
    cmd = [
        sys.executable, "-m", "ais_bench.benchmark.cli.main",
        "--config-dir", str(cfg_root),
        "--models", "qwen4_api",
        "--datasets", "qwen4_gsm8k",
        "--mode", "perf",
        "--summarizer", "default_perf",
        "--debug",
        "--num-warmups", "0",
        "--work-dir", str(out_dir),
    ]
    run_cmd(cmd, folder, env, folder / "aisbench.log")

    tables = list(folder.glob("outputs/*/*/performances/*/gsm8k.csv"))
    check(len(tables) == 1, f"Expected 1 gsm8k.csv, got {tables}")
    full_table = tables[0]
    field, rows, total_n = parse_metrics(full_table, "total")
    check(total_n == n, f"total_n {total_n} != {n}")

    if warm:
        out_min = number(rows["OutputTokens"]["Min"])
        out_max = number(rows["OutputTokens"]["Max"])
        in_avg = number(rows["InputTokens"]["Average"])
        check(out_min == cfg["output"] and out_max == cfg["output"], f"warmup output len {out_min}/{out_max}")
        res = dict(stage="warmup", case=args.case, requests=total_n, in_avg=in_avg, out_min=out_min, out_max=out_max, ttft_ms=number(rows["TTFT"]["Average"], "ms"))
        (folder / "checked.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False))
        return

    full_ttft_s = number(rows["TTFT"]["Average"], "ms") / 1000.0
    use_table = full_table
    use_stage = cfg["scoring"]
    use_field, use_rows, use_n = field, rows, total_n

    if use_stage == "stable":
        stamp = full_table.parents[2].name
        work = folder / "stable-stage"
        work.mkdir(exist_ok=False)
        dest = work / stamp / "performances" / full_table.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in ["gsm8k_details.jsonl", "db_data", "tmp"]:
            src = full_table.parent / name
            if src.exists():
                (dest / name).symlink_to(src, target_is_directory=src.is_dir())
        scmd = [
            sys.executable, "-m", "ais_bench.benchmark.cli.main",
            "--config-dir", str(cfg_root),
            "--models", "qwen4_api",
            "--datasets", "qwen4_gsm8k",
            "--mode", "perf",
            "--summarizer", "stable_stage",
            "--debug",
            "--work-dir", str(work),
            "--reuse", stamp,
        ]
        run_cmd(scmd, folder, env, work / "stable.log")
        use_table = work / stamp / "performances" / full_table.parent.name / full_table.name
        use_field, use_rows, use_n = parse_metrics(use_table, "stable")

    def delay(key, col="Average"):
        return number(use_rows[key][col], "ms")

    ttft_s = delay("TTFT") / 1000.0
    tpot_ms = delay("TPOT") if cfg["output"] > 1 else None
    qps = use_field("Request Throughput", "req/s")
    inp_tps = use_field("Input Token Throughput", "token/s")
    out_tps = use_field("Output Token Throughput", "token/s")
    actual_cc = use_field("Concurrency")

    reasons = []
    if cfg["ttft_limit_s"] and ttft_s > cfg["ttft_limit_s"]:
        reasons.append(f"TTFT>{cfg['ttft_limit_s']}s")
    if cfg["tpot_limit_ms"] and tpot_ms is not None and tpot_ms > cfg["tpot_limit_ms"]:
        reasons.append(f"TPOT>{cfg['tpot_limit_ms']}ms")

    row = dict(
        case=args.case,
        stage=args.stage,
        round=args.round,
        cc=cc,
        rr=rr,
        actual_cc=actual_cc,
        requests=total_n,
        samples=use_n,
        scoring=use_stage,
        in_avg=number(use_rows["InputTokens"]["Average"]),
        out_min=number(use_rows["OutputTokens"]["Min"]),
        out_max=number(use_rows["OutputTokens"]["Max"]),
        ttft_s=ttft_s,
        ttft_ms=ttft_s * 1000.0,
        ttft_p90_ms=delay("TTFT", "P90"),
        tpot_ms=tpot_ms,
        tpot_p90_ms=delay("TPOT", "P90") if tpot_ms is not None else None,
        itl_ms=delay("ITL") if "ITL" in use_rows else None,
        e2e_s=delay("E2EL") / 1000.0,
        input_tps=inp_tps,
        output_tps=out_tps,
        qps=qps,
        full_ttft_s=full_ttft_s,
        seed=src_meta["seed"],
        latency_fail=reasons,
        table=str(use_table),
        full_table=str(full_table),
    )
    (folder / "checked.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
