"""Driver for test_cast_dtype_matrix.py.

Runs the matrix one source dtype per subprocess (a hung/crashed case only loses its own
group), then writes results.json / results.csv / report.md into --out.

    python run_cast_matrix.py                 # base 15x15 matrix (225 cases)
    python run_cast_matrix.py --variants      # only the extra fp8 spelling cases
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "test_cast_dtype_matrix.py")
CELL = {"PASS": "PASS", "RUN_OK": "RUN_OK", "MISMATCH": "MISMATCH", "REJECTED": "REJECTED",
        "ERROR": "ERROR", "TIMEOUT": "TIMEOUT"}


def run_group(src, out_dir, kexpr, per_group_timeout):
    env = dict(os.environ, CAST_MATRIX_OUT=out_dir)
    cmd = [sys.executable, "-m", "pytest", TEST, "-q", "-p", "no:cacheprovider",
           f"-k={kexpr}", "--no-header", "-W", "ignore"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, cwd=HERE, capture_output=True, text=True, timeout=per_group_timeout)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-1500:]
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        rc, tail = "TIMEOUT", out[-1500:]
    return {"src": src, "rc": rc, "seconds": round(time.time() - t0, 1), "tail": tail}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--group-timeout", type=int, default=1800)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in os.listdir(args.out):
        if f.endswith(".json") and f != "_env.json":
            os.remove(os.path.join(args.out, f))

    groups = ["uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64",
              "fp16", "fp32", "fp64", "bf16", "fp8e4m3", "fp8e5m2", "bool"]
    logs = []
    if args.variants:
        runs = [(f"{g}V", f"src_{g}V or _to_{g}V") for g in ("fp8e4m3", "fp8e5m2")]
    else:
        runs = [(g, f"src_{g}_to and not V") for g in groups]
    for name, kexpr in runs:
        log = run_group(name, args.out, kexpr, args.group_timeout)
        logs.append(log)
        print(f"[group {name}] rc={log['rc']} {log['seconds']}s", flush=True)
        with open(os.path.join(args.out, "group_logs.json"), "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=1)
    write_report(args.out, logs)


def _verdict(rec):
    doc_ok = rec["doc_expected"] == "supported"
    st = rec["status"]
    if doc_ok:
        return "符合预期" if st == "PASS" else ("无参考值,仅运行通过" if st == "RUN_OK" else "不符合预期")
    return "符合预期(拦截)" if st == "REJECTED" else (
        "不符合预期(文档不支持但未拦截: " + st + ")" if st in ("PASS", "RUN_OK") else "符合预期(报错: " + st + ")")


def write_report(out_dir, logs):
    recs = []
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".json") and f.startswith("src_"):
            with open(os.path.join(out_dir, f), encoding="utf-8") as fh:
                recs.append(json.load(fh))
    env = {}
    if os.path.exists(os.path.join(out_dir, "_env.json")):
        with open(os.path.join(out_dir, "_env.json"), encoding="utf-8") as fh:
            env = json.load(fh)

    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["src", "dst", "src_tl", "dst_tl", "doc_expected", "status", "verdict", "seconds", "error_type", "message", "mismatch"])
        for r in recs:
            w.writerow([r["src"], r["dst"], r["src_tl"], r["dst_tl"], r["doc_expected"], r["status"], _verdict(r),
                        r["seconds"], r["error_type"], r["message"], json.dumps(r["mismatch"], ensure_ascii=False) if r["mismatch"] else ""])

    base = [r for r in recs if "V" not in r["src"] and "V" not in r["dst"]]
    done = {(r["src"], r["dst"]) for r in base}
    toks = ["uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64",
            "fp16", "fp32", "fp64", "bf16", "fp8e4m3", "fp8e5m2", "bool"]
    by = {(r["src"], r["dst"]): r for r in recs}
    counts = {}
    for r in recs:
        counts[(r["status"], _verdict(r))] = counts.get((r["status"], _verdict(r)), 0) + 1

    lines = []
    lines.append("# cast op dtype 支持矩阵测试报告")
    lines.append("")
    lines.append(f"- 环境: torch {env.get('torch')} / torch_npu {env.get('torch_npu')} / triton {env.get('triton')} / 设备 {env.get('device')} / arch bucket `{env.get('bucket')}`")
    lines.append(f"- 规则来源: `{env.get('op_dtype_config')}`")
    lines.append(f"- 用例: 已出结果 {len(recs)} 条 (基础 15x15 矩阵 {len(base)}/225); 分组日志见 `group_logs.json`")
    lines.append("- 每格含义: PASS 结果与 CPU 参考一致 | MISMATCH 跑通但数值不一致 | REJECTED 被 dtype guard 前端拦截 | ERROR 编译/运行报错 | 缺失 = 未跑出结果(超时/进程崩溃)")
    lines.append("")
    lines.append("## 结果统计")
    lines.append("")
    lines.append("| 状态 | 判定 | 数量 |")
    lines.append("|---|---|---|")
    for (st, v), n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {st} | {v} | {n} |")
    lines.append("")
    lines.append("## 基础 15x15 矩阵 (行=源 dtype, 列=目标 dtype)")
    lines.append("")
    lines.append("| src \\ dst | " + " | ".join(toks) + " |")
    lines.append("|---|" + "---|" * len(toks))
    for s in toks:
        row = []
        for d in toks:
            r = by.get((s, d))
            if r is None:
                row.append("-" if (s, d) not in done else "?")
            else:
                row.append(CELL.get(r["status"], r["status"]))
        lines.append(f"| {s} | " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## 逐组合结果")
    lines.append("")
    lines.append("| # | 源 | 目标 | 文档预期 | 结果 | 判定 | 耗时(s) | 报错/差异信息 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(recs, 1):
        msg = r["message"] or (json.dumps(r["mismatch"], ensure_ascii=False) if r["mismatch"] else "")
        msg = str(msg).replace("|", "\\|")
        lines.append(f"| {i} | {r['src']} | {r['dst']} | {r['doc_expected']} | {r['status']} | {_verdict(r)} | {r['seconds']} | {msg} |")
    lines.append("")
    lines.append("## 不符合预期的组合")
    lines.append("")
    bad = [r for r in recs if _verdict(r).startswith("不符合预期")]
    if not bad:
        lines.append("无")
    for r in bad:
        lines.append(f"- {r['src']} -> {r['dst']} (文档预期 {r['doc_expected']}): {r['status']} {_verdict(r)} — {r['error_type'] or ''} {r['message'] or r['mismatch'] or ''}")
    lines.append("")
    lines.append("## 分组运行日志")
    lines.append("")
    for lg in logs:
        lines.append(f"### {lg['src']} (rc={lg['rc']}, {lg['seconds']}s)")
        lines.append("```")
        lines.append(lg["tail"].strip()[-1500:])
        lines.append("```")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"report -> {os.path.join(out_dir, 'report.md')}  ({len(recs)} results)")


if __name__ == "__main__":
    main()
