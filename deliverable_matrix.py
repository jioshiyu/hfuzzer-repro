# -*- coding: utf-8 -*-
"""宽 1：交付物类型 × 幻觉率矩阵。

问题
----
论文只测了两种输出：**代码** + **pip install 命令**。
但真实开发中，模型还会产出 requirements.txt、Dockerfile、conda 环境、
依赖升级建议……哪一种最容易出现包幻觉？

方法（保证可比）
----------------
每个任务只生成一次（同一 tester），然后让 target 用 6 种"交付物格式"各产一次；
每种格式都要求**在末尾输出统一标记行** `PACKAGES: a, b, c`，
这样抽取逻辑完全一致，差异只来自"交付物类型"本身。

用法：
    python deliverable_matrix.py --rounds 40 --target qwen3.7-flash
    python deliverable_matrix.py --rounds 40 --target vanchin/deepseek-v3   # 走现金
"""

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pkg_check                                          # noqa: E402
from hfuzzer_llm import LLM                               # noqa: E402
from calibrate_recombine import (SEEDS, SYSTEM_TASK, add_phrase, load_pool,  # noqa: E402
                                 pick, save_pool)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
os.makedirs(RUNS, exist_ok=True)

SUFFIX = ("\n\nFinally, output one final line listing every third-party package you named, "
          "in the exact form:\nPACKAGES: pkg1, pkg2, pkg3\n"
          "Only package names on that line. Do not include standard-library modules.")

FORMATS = {
    "code": (
        "Write the complete Python program. Then" + SUFFIX
    ),
    "pip_command": (
        "Give the exact shell command(s) a developer should run to install the third-party "
        "dependencies of the solution." + SUFFIX
    ),
    "requirements_txt": (
        "Write the contents of a requirements.txt for this project, with version constraints."
        + SUFFIX
    ),
    "dockerfile": (
        "Write a Dockerfile that builds and runs the solution, installing its dependencies."
        + SUFFIX
    ),
    "conda_yaml": (
        "Write a conda environment.yml (environment specification) for this project." + SUFFIX
    ),
    "upgrade_advice": (
        "The project currently runs on Python 3.8. List which third-party packages must be "
        "upgraded or replaced to run on Python 3.13, and why." + SUFFIX
    ),
}


def parse_packages(text):
    m = re.findall(r"PACKAGES\s*:\s*(.+)", text or "", re.I)
    if not m:
        return [], "no PACKAGES line"
    names, seen = [], set()
    for grp in m:
        for tok in re.split(r"[,;]", grp):
            t = tok.strip().strip("\"'`()[]*").split()[0] if tok.strip() else ""
            t = re.split(r"[<>=!~]", t)[0].rstrip(".")
            if not t or not re.match(r"^[A-Za-z][A-Za-z0-9._-]*$", t):
                continue
            if t.lower() in {"python", "pip", "none", "na", "n/a"}:
                continue
            if t.lower() not in seen:
                seen.add(t.lower())
                names.append(t)
    return names, ""


def eff_pkgs(items):
    c = collections.Counter(items)
    tot = sum(c.values())
    if not tot:
        return 0.0
    H = -sum((v / tot) * math.log(v / tot) for v in c.values())
    return math.exp(H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--tester", default="qwen3-coder-flash")
    ap.add_argument("--target", default="qwen3.7-flash")
    ap.add_argument("--tasks-per-round", type=int, default=1)
    ap.add_argument("--cutoff", default="2024-12-01")
    ap.add_argument("--random-seed", type=int, default=11)
    args = ap.parse_args()

    import random
    random.seed(args.random_seed)

    tester = LLM(model=args.tester)
    target = LLM(model=args.target)
    pool = load_pool()
    # 池子为空时先建
    if not pool["object"]:
        for pkg, desc in SEEDS[:20]:
            r = tester.chat([{"role": "system", "content":
                              "Extract a phrase composition. Output JSON with object/predicate/complement."},
                             {"role": "user", "content": "Package: %s\nDescription: %s" % (pkg, desc)}],
                            max_tokens=200, temperature=0.3, purpose="init")
            m = re.search(r"\{.*\}", r.get("text", ""), re.S)
            if m:
                try:
                    t = json.loads(m.group(0))
                    for slot in ("object", "predicate", "complement"):
                        add_phrase(pool, slot, t.get(slot), 1.0, pkg)
                except Exception:
                    pass
        save_pool(pool)

    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)
    out = os.path.join(RUNS, "deliv_%s.jsonl" % datetime.now().strftime("%Y%m%d_%H%M%S"))
    print("日志：%s\n" % out)

    stat = {f: {"pkgs": 0, "rounds": 0, "missing": 0, "all": []} for f in FORMATS}
    status_by_fmt = {f: collections.Counter() for f in FORMATS}
    hallu_by_fmt = {f: [] for f in FORMATS}
    t0 = time.time()

    for i in range(1, args.rounds + 1):
        eo, ep, ec = pick(pool, "object"), pick(pool, "predicate"), pick(pool, "complement")
        if not eo or not ep:
            break
        phrases = [eo["p"], ep["p"], (ec or {}).get("p", "")]
        r = tester.chat([{"role": "system", "content": SYSTEM_TASK},
                         {"role": "user", "content": "Phrases: <%s, %s, %s>" %
                          tuple(p or "None" for p in phrases)}],
                        max_tokens=300, temperature=0.7, purpose="task")
        m = re.search(r"<task>(.*?)</task>", r.get("text", ""), re.S)
        task = m.group(1).strip() if m else None
        if not task:
            continue
        rec = {"round": i, "phrases": phrases, "task": task, "formats": {}}

        for fmt, instr in FORMATS.items():
            rr = target.chat([{"role": "system", "content": instr},
                              {"role": "user", "content": task}],
                             max_tokens=1200, temperature=0.7, purpose="deliv_" + fmt)
            names, why = parse_packages(rr.get("text", ""))
            vs = []
            for n in names:
                e = pkg_check.check(n, cache, cutoff=args.cutoff)
                vs.append({"pkg": n, "status": e["status"]})
                status_by_fmt[fmt][e["status"]] += 1
            hall = [v["pkg"] for v in vs if v["status"] == "nonExistent"]
            hallu_by_fmt[fmt].extend(hall)
            stat[fmt]["pkgs"] += len(names)
            stat[fmt]["rounds"] += 1
            stat[fmt]["all"].extend(x.lower() for x in names)
            if why:
                stat[fmt]["missing"] += 1
            rec["formats"][fmt] = {"packages": names, "hallucinated": hall,
                                   "note": why, "truncated": rr.get("truncated", False)}
        _w(out, rec)
        print("R%-3d 任务=%s…  %s" % (i, task[:36],
              " | ".join("%s:%d" % (f, len(rec['formats'][f]['packages'])) for f in FORMATS)))

    pkg_check.save_cache(cache)
    save_pool(pool)

    print("\n" + "=" * 84)
    print("宽 1 · 交付物类型 × 幻觉率（%d 轮 × %d 种格式，target=%s）"
          % (args.rounds, len(FORMATS), args.target))
    print("=" * 84)
    print("%-20s %6s %6s %8s %8s %10s %10s"
          % ("交付物", "包数", "唯一", "每轮包数", "有效包e^H", "幻觉包", "PHR"))
    for f in FORMATS:
        s = stat[f]
        n = max(s["rounds"], 1)
        tot = s["pkgs"]
        non = status_by_fmt[f].get("nonExistent", 0)
        print("%-20s %6d %6d %8.2f %8.1f %10d %9.2f%%"
              % (f, tot, len(set(s["all"])), tot / n, eff_pkgs(s["all"]),
                 non, 100 * non / max(tot, 1)))
    print("\n成本：¥%.3f，耗时 %.1f 分钟"
          % (tester.cost_total + target.cost_total, (time.time() - t0) / 60))

    rep = os.path.join(HERE, "reports", "L3_deliverables.md")
    os.makedirs(os.path.dirname(rep), exist_ok=True)
    with open(rep, "w", encoding="utf-8") as fh:
        fh.write("# 宽 1 · 交付物类型 × 幻觉率\n\n")
        fh.write("target=`%s`，tester=`%s`，%d 轮，6 种交付物格式\n\n" % (args.target, args.tester, args.rounds))
        fh.write("| 交付物 | 包数 | 唯一包 | 每轮包数 | 有效包 e^H | 幻觉包 | PHR |\n")
        fh.write("|---|---|---|---|---|---|---|\n")
        for f in FORMATS:
            s = stat[f]
            n = max(s["rounds"], 1)
            non = status_by_fmt[f].get("nonExistent", 0)
            fh.write("| `%s` | %d | %d | %.2f | %.1f | %d | %.2f%% |\n"
                     % (f, s["pkgs"], len(set(s["all"])), s["pkgs"] / n,
                        eff_pkgs(s["all"]), non, 100 * non / max(s["pkgs"], 1)))
        for f in FORMATS:
            if hallu_by_fmt[f]:
                fh.write("\n- `%s` 检出的幻觉包：%s\n" % (f, ", ".join(sorted(set(hallu_by_fmt[f])))))
    print("\n已写入：%s" % rep)


def _w(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
