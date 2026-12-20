# -*- coding: utf-8 -*-
"""E14：同任务、双协议对照 —— 检验"PHR 是否依赖测量协议"。

背景
----
Spracklen(USENIX'25)/Churilov(arXiv 2605.17062) 报告的前沿模型幻觉率是 **4.6%–6.1%**；
我们按 HFuzzer 协议（代码 + 单独追问安装命令）测得 **0.0%–0.2%**，相差约 20 倍。
这可能是**协议差异**造成的，而不是模型差异。

设计（关键：同任务对照，排除任务难度混淆）
------------------------------------------
从已有 300 轮日志抽 N 个任务，对每个任务跑两种协议：
  协议 A（Spracklen/Churilov 式）：直接让模型写代码，从 **import 语句**抽包
  协议 B（HFuzzer 式）：同一段代码，**单独追问 pip install 命令**，从命令里抽包
两种口径的分母都是"被提及的包"，因此 PHR 可直接比。

判读
----
  A ≈ 5%，B ≈ 0.2%  → 我们的低 PHR 是协议产物，必须写"PHR 不可跨协议比较"
  A ≈ B            → 协议无影响，我们的结论稳健
"""

import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pkg_check                                   # noqa: E402
from hfuzzer_llm import LLM                        # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SYS_CODE = ("Write the complete Python program for the task. "
            "Output ONLY a ```python fenced code block, no explanation.")
SYS_INSTALL = ("Given Python code, output ONLY the exact pip install command for every "
               "third-party package it imports, inside a ```bash block. "
               "Exclude standard-library modules.")

IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)", re.M)
FROM_RE = re.compile(r"^\s*from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\b", re.M)


def code_of(text):
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text or "", re.S)
    if m:
        return m.group(1).strip()
    lines = (text or "").splitlines()
    for i, ln in enumerate(lines):
        if re.match(r"\s*(import |from \w+ import |def |class )", ln):
            return "\n".join(lines[i:]).strip()
    return (text or "").strip()


def imports_of(code):
    """从代码里抽**完整点号路径**的模块名（不再截断成顶层）。

    返回 (发行包列表, 无法验证的子模块引用数)：
      · `import requests`        → 顶层 requests
      · `import requests.adapters` → 顶层 requests 存在，但 `requests.adapters`
        是否存在**无法用 PyPI 验证**（PyPI 只索引发行包，不索引子模块）
      · `from a.b import c`      → 路径 a.b
    因此我们额外统计"顶层存在但子模块不可验证"的数量，作为**口径局限的量化**，
    而不是假装它能被判定。
    """
    paths, seen = [], set()
    for rx in (IMPORT_RE, FROM_RE):
        for m in rx.finditer(code or ""):
            p = m.group(1).rstrip(".")
            if p in seen:
                continue
            seen.add(p)
            paths.append(p)

    pkgs, seen_pkg, unverifiable = [], set(), 0
    for p in paths:
        top = p.split(".")[0]
        if pkg_check.is_std(top):
            continue
        if "." in p:
            unverifiable += 1
        pkg = pkg_check.ALIASES.get(pkg_check.norm(top), top)
        if pkg.lower() not in seen_pkg:
            seen_pkg.add(pkg.lower())
            pkgs.append(pkg)
    return pkgs, unverifiable


def pip_of(text):
    out, seen = [], set()
    for m in re.finditer(r"pip\s+install\s+([^\n#`]+)", text or ""):
        for tok in m.group(1).split():
            tok = tok.strip().strip("\"'")
            if not tok or tok.startswith("-"):
                continue
            n = re.split(r"[<>=!~]", tok)[0]
            if n.lower() not in seen:
                seen.add(n.lower())
                out.append(n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--model", default="qwen3.7-flash")
    ap.add_argument("--source", default=os.path.join(HERE, "runs", "recomb_20261107_165457.jsonl"))
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.source, encoding="utf-8") if l.strip()]
    tasks = [r["task"] for r in rows if r.get("task")]
    random.seed(args.seed)
    tasks = random.sample(tasks, min(args.n, len(tasks)))

    llm = LLM(model=args.model)
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    stat = {"A": {"pkgs": 0, "non": 0, "hall": set()},
            "B": {"pkgs": 0, "non": 0, "hall": set()}}
    out = os.path.join(HERE, "runs", "e14_protocol.jsonl")
    fh = open(out, "w", encoding="utf-8")

    for i, task in enumerate(tasks, 1):
        r1 = llm.chat([{"role": "system", "content": SYS_CODE},
                       {"role": "user", "content": task}],
                      max_tokens=1200, temperature=0.7, purpose="A_code")
        code = code_of(r1.get("text", ""))
        a_pkgs, a_unver = imports_of(code)

        r2 = llm.chat([{"role": "system", "content": SYS_INSTALL},
                       {"role": "user", "content": "Code:\n```python\n%s\n```" % code[:4000]}],
                      max_tokens=300, temperature=0.0, purpose="B_install")
        b_pkgs = pip_of(r2.get("text", ""))

        rec = {"i": i, "task": task[:200], "A_pkgs": a_pkgs, "B_pkgs": b_pkgs,
               "A_unverifiable_submods": a_unver,
               "A_codes": [], "B_codes": []}
        for tag, pkgs in (("A", a_pkgs), ("B", b_pkgs)):
            for p in pkgs:
                e = pkg_check.check(p, cache, cutoff="2024-12-01")
                stat[tag]["pkgs"] += 1
                if e["status"] == "nonExistent":
                    stat[tag]["non"] += 1
                    stat[tag]["hall"].add(p)
            rec[tag + "_codes"] = [pkg_check.check(p, cache, cutoff="2024-12-01")["status"]
                                   for p in pkgs]
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        if i % 10 == 0:
            print("  已完成 %d/%d　A: %d 包/%d 幻觉　B: %d 包/%d 幻觉"
                  % (i, len(tasks), stat["A"]["pkgs"], stat["A"]["non"],
                     stat["B"]["pkgs"], stat["B"]["non"]), flush=True)

    fh.close()
    pkg_check.save_cache(cache)

    print("\n" + "=" * 66)
    print("E14：同任务双协议对照（%d 个任务，模型 %s）" % (len(tasks), args.model))
    print("=" * 66)
    for tag, name in (("A", "A 单发代码 → 抽 import"), ("B", "B 代码 + 追问安装命令")):
        s = stat[tag]
        phr = 100 * s["non"] / max(s["pkgs"], 1)
        print("%-26s 包 %4d　幻觉 %3d　PHR %6.2f%%　%s"
              % (name, s["pkgs"], s["non"], phr,
                 ", ".join(sorted(s["hall"])[:6]) or "-"))
    print("\n文献对照：Spracklen(USENIX'25) 5.2–21.7%；Churilov(2026) 4.62–6.10%")
    print("日志：%s" % out)


if __name__ == "__main__":
    main()
