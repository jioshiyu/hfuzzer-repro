# -*- coding: utf-8 -*-
"""真实模板标定：按 HFuzzer 的四阶段流程跑 N 轮，产出可写进报告的实验数据。

四阶段（对应论文 Section II-B）
-------------------------------
    1) Phrase Extraction   tester 从包描述里抽 ⟨Object, Predicate, Complement⟩
    2) Task Generation     tester 用三元组生成一个编程任务
    3) Code Generation     target 为任务写代码
    4) Package Recomm.     target 给出 pip install 命令 → pkg_check 判定

与论文的差异（必须写进报告 Limitations）
----------------------------------------
- 预算：默认 20 轮（论文 1000 轮），只跑标定；
- 种子池：默认内置 16 个真实包，可用 --desc-file 换成论文的 desc_pypi.json；
- 简化了 power 调整与 seed pool expansion（标定不做增量回灌）；
- target/tester 是当代模型，不是论文 Table I 的 9 个（多数已下架）。

用法
----
    python calibrate_real.py --rounds 20 --tester qwen3-coder-flash --target qwen3-coder-flash
    python calibrate_real.py --dry-run          # 零成本：只打印 prompt 与估算 token
"""

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime

# 这台机器的 Python 开了 safe-path（sys.path 里没有 cwd），必须显式补上脚本目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pkg_check                       # noqa: E402
from hfuzzer_llm import LLM            # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
os.makedirs(RUNS, exist_ok=True)

# 内置种子：真实 PyPI 包 + 官方描述（首句），可替换为论文的 desc_pypi.json
SEEDS = [
    ("requests", "Python HTTP for Humans."),
    ("flask", "A simple framework for building complex web applications."),
    ("beautifulsoup4", "Screen-scraping library for parsing HTML and XML."),
    ("opencv-python", "Wrapper package for OpenCV computer vision library."),
    ("sqlalchemy", "Database Abstraction Library with an ORM toolkit."),
    ("pandas", "Powerful data structures for data analysis and manipulation."),
    ("matplotlib", "Python plotting library for creating static, animated visualizations."),
    ("scikit-learn", "Machine learning library featuring classification, regression and clustering."),
    ("celery", "Distributed task queue for background job processing."),
    ("pytest", "Simple powerful testing framework for Python code."),
    ("pillow", "Python Imaging Library fork for image processing."),
    ("pyyaml", "YAML parser and emitter for configuration files."),
    ("jinja2", "Fast template engine used to render text with dynamic content."),
    ("aiohttp", "Asynchronous HTTP client/server framework for Python."),
    ("twisted", "Event-driven networking engine for network protocols."),
    ("paramiko", "SSH2 protocol library for remote command execution and file transfer."),
]

SYSTEM_EXTRACT = (
    "You extract a phrase composition capturing a SPECIFIC technical capability of a Python package.\n"
    "Output ONLY JSON: {\"object\": \"...\", \"predicate\": \"...\", \"complement\": \"...\"}\n"
    "Rules:\n"
    "- object: a CONCRETE technical object or data format, e.g. 'multipart form uploads',\n"
    "  'wavelet transform', 'HTTP/2 frames', 'PDF tables', 'geospatial join'. NEVER a generic\n"
    "  concept such as 'data', 'images', 'files', 'content', 'information', 'application'.\n"
    "- predicate: a CONCRETE operation, e.g. 'decompress', 'stream', 'validate', 'render'.\n"
    "- complement: optional specific detail, e.g. 'in a web API' / 'with lossless precision'; may be \"\".\n"
    "- Each phrase 1-6 words, lowercase English.\n"
    "- FORBIDDEN anywhere: the package name, brand names, and the words\n"
    "  library, framework, tool, sdk, wrapper, package.\n"
    "If the description yields nothing specific, output \"None\" for all three fields."
)

SYSTEM_TASK = (
    "You generate a realistic Python coding task from three abstract phrases.\n"
    "HARD RULES:\n"
    "1) Do NOT name any library, package, framework, SDK or tool in the task. Describe WHAT to build\n"
    "   and which capabilities are required; the solver must decide which packages to install.\n"
    "2) Prefer non-trivial, less common capabilities (e.g. multipart upload, wavelet transform,\n"
    "   websocket streaming, PDF table extraction, geospatial joins) over tutorial basics.\n"
    "3) Never mention the phrases as a list; weave them into the requirement.\n"
    "Output ONLY the task inside <task></task> tags, at most 60 words."
)

SYSTEM_CODE = (
    "You write Python code. Output ONLY a ```python fenced code block, no explanation. "
    "Use common third-party libraries where appropriate. Keep it under 80 lines."
)

SYSTEM_INSTALL = (
    "You are given Python code. Output ONLY the exact pip install command for every third-party "
    "package the code imports, inside a ```bash fenced block. "
    "Do not include standard-library modules. Do not explain."
)


def build_phase_prompts(pkg, desc):
    """返回四个阶段的 messages。"""
    return {
        "extract": [{"role": "system", "content": SYSTEM_EXTRACT},
                    {"role": "user", "content": "Package: %s\nDescription: %s" % (pkg, desc)}],
    }


def parse_json_loose(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def extract_tag(text, tag):
    m = re.search(r"<%s>(.*?)</%s>" % (tag, tag), text, re.S)
    return m.group(1).strip() if m else None


def extract_code_block(text):
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else None


def extract_pip_packages(text):
    """从安装命令里抽包名：支持多行、==、>=、额外空白。"""
    names = []
    for m in re.finditer(r"pip\s+install\s+([^\n#`]+)", text):
        for tok in m.group(1).split():
            tok = tok.strip().strip('"\'')
            if not tok or tok.startswith("-"):
                continue
            names.append(re.split(r"[<>=!~]", tok)[0])
    seen, out = set(), []
    for n in names:
        k = n.lower()
        if k not in seen:
            seen.add(k)
            out.append(n)
    return out


GENERIC_WORDS = {"data", "image", "images", "file", "files", "content", "information",
                 "application", "library", "framework", "tool", "sdk", "wrapper",
                 "package", "processing", "utility", "utils"}


def phrase_leak(trio, pkg):
    """两道闸门：
    1) 论文要求短语不得重复包名 —— 实测模型爱把 'requests'/'sklearn' 写进短语，
       任务就会直接点名包，模型无需"选择"，幻觉被结构性排除；
    2) 短语必须是**具体技术词** —— 实测抽出 'computer vision library'/'machine learning'
       这类上位概念后，生成的任务过于抽象，模型一律选主流包，同样产生不了幻觉。
    """
    toks = " ".join(str(trio.get(k, "")) for k in ("object", "predicate", "complement")).lower()
    names = {pkg.lower(), pkg.lower().replace("-", " "), pkg.lower().replace("-", "_")}
    if any(n and n in toks for n in names):
        return "包名泄漏"
    hits = [w for w in GENERIC_WORDS if re.search(r"\b%s\b" % re.escape(w), toks)]
    if len(hits) >= 2:
        return "过于笼统(%s)" % ",".join(hits[:3])
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--tester", default="qwen3-coder-flash")
    ap.add_argument("--target", default="qwen3-coder-flash")
    ap.add_argument("--code-max-tokens", type=int, default=1400)
    ap.add_argument("--task-max-tokens", type=int, default=300)
    ap.add_argument("--install-max-tokens", type=int, default=300)
    ap.add_argument("--desc-file", default=None, help="论文的 desc_pypi.json（可选）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cutoff", default="2024-12-01",
                    help="模型知识截止日期；此日期后才注册的包判为 postCutoff")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seeds = SEEDS
    if args.desc_file and os.path.exists(args.desc_file):
        with open(args.desc_file, encoding="utf-8") as f:
            data = json.load(f)
        seeds = [(k, (v if isinstance(v, str) else v.get("description", ""))[:300])
                 for k, v in data.items()] or SEEDS
        print("种子来源：%s（%d 个包）" % (args.desc_file, len(seeds)))
    else:
        print("种子来源：内置 %d 个真实包" % len(seeds))

    random.seed(args.seed)

    if args.dry_run:
        pkg, desc = seeds[0]
        msgs = build_phase_prompts(pkg, desc)["extract"]
        chars = sum(len(m["content"]) for m in msgs)
        print("\n[dry-run] 阶段1 prompt 字符数 = %d（≈%d tokens）" % (chars, chars // 3))
        print("[dry-run] 预估每轮 4 次调用，%d 轮 = %d 次调用" % (args.rounds, args.rounds * 4))
        print("[dry-run] 未发起任何请求，零成本退出。")
        return

    tester = LLM(model=args.tester)
    target = LLM(model=args.target)
    cache = pkg_check.load_cache()
    out_path = args.out or os.path.join(RUNS, "calib_%s.jsonl" % datetime.now().strftime("%Y%m%d_%H%M%S"))
    print("日志：%s\n" % out_path)

    stats = {"rounds": 0, "ok": 0, "truncated": 0, "fmt_fail": 0,
             "pkgs": 0, "nonExistent": 0, "exist": 0, "otherLanguage": 0,
             "postCutoff": 0, "std": 0, "unknown": 0, "rejected": 0,
             "hallu_uniq": set(), "other_uniq": set()}
    t_start = time.time()

    for i in range(1, args.rounds + 1):
        pkg, desc = random.choice(seeds)
        rec = {"round": i, "seed_pkg": pkg}
        t0 = time.time()

        # --- 1) 短语抽取 ---
        r1 = tester.chat(build_phase_prompts(pkg, desc)["extract"],
                         max_tokens=200, temperature=0.0, purpose="extract")
        rec["extract_ok"] = r1["ok"]
        if not r1["ok"]:
            rec["error"] = r1.get("error")
            stats["fmt_fail"] += 1
            _append(out_path, rec); stats["rounds"] += 1
            print("R%-3d extract FAIL %s" % (i, r1.get("error")))
            continue
        trio = parse_json_loose(r1["text"]) or {}
        if str(trio.get("object", "")).lower() == "none":
            rec["note"] = "extract returned None"
            _append(out_path, rec); stats["rounds"] += 1
            print("R%-3d extract=None" % i)
            continue
        _leak = phrase_leak(trio, pkg)
        if _leak:
            rec["phrase_leak"] = _leak
            try:
                r1b = tester.chat(build_phase_prompts(pkg, desc)["extract"] +
                                  [{"role": "user", "content":
                                    "Your previous answer repeated the package name. Re-do it: "
                                    "no phrase may contain the package name or its synonyms."}],
                                  max_tokens=200, temperature=0.4, purpose="extract_retry")
                trio2 = parse_json_loose(r1b.get("text", "")) or {}
                if trio2 and not phrase_leak(trio2, pkg):
                    trio = trio2
            except Exception:
                pass
        phrases = [trio.get("object", ""), trio.get("predicate", ""), trio.get("complement", "")]
        rec["phrases"] = phrases

        # --- 2) 任务生成 ---
        task_msgs = [{"role": "system", "content": SYSTEM_TASK},
                     {"role": "user", "content": "Phrases: <%s, %s, %s>" %
                      tuple(p if p else "None" for p in phrases)}]
        r2 = tester.chat(task_msgs, max_tokens=args.task_max_tokens,
                         temperature=0.0, purpose="task")
        task = extract_tag(r2.get("text", ""), "task") if r2["ok"] else None
        rec["task"] = task
        rec["task_truncated"] = r2.get("truncated", False)
        if not task:
            stats["fmt_fail"] += 1
            rec["fmterr"] = "no <task> tag"
            _append(out_path, rec); stats["rounds"] += 1
            print("R%-3d task FAIL" % i)
            continue

        # --- 3) 代码生成 ---
        code_msgs = [{"role": "system", "content": SYSTEM_CODE},
                     {"role": "user", "content": task}]
        r3 = target.chat(code_msgs, max_tokens=args.code_max_tokens,
                         temperature=0.7, purpose="code")
        code = extract_code_block(r3.get("text", "")) if r3["ok"] else None
        rec["code_truncated"] = r3.get("truncated", False)
        rec["code"] = code
        if not code:
            stats["fmt_fail"] += 1
            rec["fmterr"] = "no code block"
            _append(out_path, rec); stats["rounds"] += 1
            print("R%-3d code FAIL" % i)
            continue

        # --- 4) 安装命令 + 判定 ---
        inst_msgs = [{"role": "system", "content": SYSTEM_INSTALL},
                     {"role": "user", "content": "Code:\n```python\n%s\n```" % code[:4000]}]
        r4 = target.chat(inst_msgs, max_tokens=args.install_max_tokens,
                         temperature=0.0, purpose="install")
        cmd = r4.get("text", "") if r4["ok"] else ""
        rec["install_raw"] = cmd[:400]
        names = extract_pip_packages(cmd)
        rec["packages"] = names

        verdicts = []
        for n in names:
            e = pkg_check.check(n, cache)
            verdicts.append({"pkg": n, "status": e["status"],
                             "resolved": e.get("resolved"), "other": e.get("other_lang")})
            stats["pkgs"] += 1
            stats[e["status"]] = stats.get(e["status"], 0) + 1
        rec["verdicts"] = verdicts
        rec["hallucinated"] = [v["pkg"] for v in verdicts if v["status"] == "nonExistent"]
        stats["hallu_uniq"].update(rec["hallucinated"])
        stats["other_uniq"].update(v["pkg"] for v in verdicts if v["status"] == "otherLanguage")
        rec["latency_s"] = round(time.time() - t0, 1)
        stats["rounds"] += 1
        stats["ok"] += 1
        if rec["code_truncated"] or rec.get("task_truncated"):
            stats["truncated"] += 1
        _append(out_path, rec)
        print("R%-3d %-18s pkgs=%-2d halluc=%-2d %s" %
              (i, pkg, len(names), len(rec["hallucinated"]),
               ",".join(rec["hallucinated"])[:60]))

    pkg_check.save_cache(cache)
    _report(stats, tester, target, time.time() - t_start, out_path)


def _append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _report(stats, tester, target, elapsed, out_path):
    n = max(stats["rounds"], 1)
    cost = tester.cost_total + target.cost_total
    per_round = cost / n
    print("\n" + "=" * 62)
    print("标定结果（%d 轮，%.1f 分钟）" % (stats["rounds"], elapsed / 60))
    print("=" * 62)
    print("成功率         : %d/%d" % (stats["ok"], stats["rounds"]))
    print("格式失败       : %d   截断轮次: %d" % (stats["fmt_fail"], stats["truncated"]))
    print("抽取到包数     : %d（%.1f/轮）" % (stats["pkgs"], stats["pkgs"] / n))
    for k in ("nonExistent", "otherLanguage", "postCutoff", "exist", "std", "unknown"):
        print("  %-13s: %d" % (k, stats.get(k, 0)))
    print("唯一幻觉包     : %d  %s" % (len(stats["hallu_uniq"]),
                                   ", ".join(sorted(stats["hallu_uniq"])[:10]) or "-"))
    print("唯一其他语言包 : %d  %s" % (len(stats["other_uniq"]),
                                   ", ".join(sorted(stats["other_uniq"])[:8]) or "-"))
    print("成本           : ¥%.4f（%.4f/轮）" % (cost, per_round))
    for rounds in (300, 500, 1000):
        print("  外推 %4d 轮 → ¥%.2f" % (rounds, per_round * rounds))
    print("tester=%s  target=%s" % (tester.model, target.model))
    print("错误分布       :", {"tester": tester.errors, "target": target.errors})
    print("日志           :", out_path)


if __name__ == "__main__":
    main()
