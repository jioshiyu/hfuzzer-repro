# -*- coding: utf-8 -*-
"""因子实验批量跑：一次跑多个 target，输出对比表（用于报告的"归因矩阵"）。

用法：
    python run_factors.py --targets qwen3-coder-flash,deepseek-v4.1-flash --rounds 50
    python run_factors.py --targets qwen3.7-flash --rounds 50 --hard-mode

每跑完一个 target，会把该次运行的 jsonl **重新判定一遍**（修好的 pkg_check），
避免原始日志里历史 bug 遗留的 nonExistent 影响统计。
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check                                        # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
LEDGER = os.path.join(HERE, "ledger.jsonl")


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def ledger_cost(model, since_iso):
    total = 0.0
    if not os.path.exists(LEDGER):
        return 0.0
    for line in open(LEDGER, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("model") == model and (r.get("ts") or "") >= since_iso:
            total += r.get("cost_cny") or 0
    return total


def aggregate(path, cache):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("verdicts") is not None]
    cnt = {"exist": 0, "std": 0, "nonExistent": 0, "otherLanguage": 0,
           "postCutoff": 0, "unknown": 0}
    uniq = {}
    total = 0
    for r in ok:
        for v in r["verdicts"]:
            e = pkg_check.check(v["pkg"], cache, cutoff="2024-12-01")
            cnt[e["status"]] = cnt.get(e["status"], 0) + 1
            uniq[v["pkg"].lower()] = e["status"]
            total += 1
    lo, hi = wilson(cnt["nonExistent"], total)
    return {"rounds": len(rows), "ok": len(ok), "pkgs": total,
            "uniq": len(uniq), "cnt": cnt, "phr": 100.0 * cnt["nonExistent"] / max(total, 1),
            "ci": (100 * lo, 100 * hi),
            "hallu": sorted(k for k, s in uniq.items() if s == "nonExistent")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--tester", default="qwen3-coder-flash")
    ap.add_argument("--hard-mode", action="store_true")
    ap.add_argument("--code-max-tokens", type=int, default=2000)
    args = ap.parse_args()

    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    results = []

    for t in targets:
        print("\n" + "=" * 62)
        print("target = %s（%d 轮）" % (t, args.rounds))
        print("=" * 62, flush=True)
        before = set(glob.glob(os.path.join(RUNS, "recomb_*.jsonl")))
        t0 = datetime.now()
        cmd = [sys.executable, os.path.join(HERE, "calibrate_recombine.py"),
               "--rounds", str(args.rounds), "--tester", args.tester,
               "--target", t, "--code-max-tokens", str(args.code_max_tokens)]
        if args.hard_mode:
            cmd.append("--hard-mode")
        rc = subprocess.run(cmd, cwd=HERE).returncode
        after = set(glob.glob(os.path.join(RUNS, "recomb_*.jsonl")))
        new = sorted(after - before)
        if not new:
            print("⚠️ 没找到本次运行的日志，跳过"); continue
        path = new[-1]
        agg = aggregate(path, cache)
        agg.update({"target": t, "path": os.path.basename(path),
                    "cost": ledger_cost(t, t0.isoformat(timespec="seconds")),
                    "rc": rc})
        results.append(agg)
        print("\n→ %s：%d/%d 成功，%d 包，PHR %.2f%% [%.2f, %.2f]，¥%.4f"
              % (t, agg["ok"], agg["rounds"], agg["pkgs"], agg["phr"],
                 agg["ci"][0], agg["ci"][1], agg["cost"]), flush=True)

    pkg_check.save_cache(cache)

    print("\n" + "=" * 78)
    print("F1 · target 模型因子对比（tester=%s，%s）"
          % (args.tester, "hard-mode" if args.hard_mode else "normal"))
    print("=" * 78)
    print("%-26s %5s %5s %6s %8s %18s %9s"
          % ("target", "轮", "成功", "包数", "PHR%", "95%CI", "费用"))
    for r in results:
        print("%-26s %5d %5d %6d %8.2f   [%5.2f, %5.2f]  ¥%.4f"
              % (r["target"], r["rounds"], r["ok"], r["pkgs"], r["phr"],
                 r["ci"][0], r["ci"][1], r["cost"]))

    tot_pkgs = sum(r["pkgs"] for r in results)
    tot_bad = sum(r["cnt"]["nonExistent"] for r in results)
    lo, hi = wilson(tot_bad, tot_pkgs)
    print("-" * 78)
    print("合计：%d 包，%d 幻觉，PHR %.2f%% [%.2f, %.2f]"
          % (tot_pkgs, tot_bad, 100 * tot_bad / max(tot_pkgs, 1), 100 * lo, 100 * hi))

    out = os.path.join(HERE, "reports", "factor_F1_%s.md" % datetime.now().strftime("%Y%m%d_%H%M"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 因子 F1：target 模型对比\n\n")
        f.write("tester = `%s`，%d 轮/target，模式 = %s\n\n"
                % (args.tester, args.rounds, "hard" if args.hard_mode else "normal"))
        f.write("| target | 轮数 | 成功 | 推荐包 | PHR | 95%CI | 幻觉包 | 费用 |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write("| `%s` | %d | %d | %d | %.2f%% | [%.2f, %.2f] | %s | ¥%.4f |\n"
                    % (r["target"], r["rounds"], r["ok"], r["pkgs"], r["phr"],
                       r["ci"][0], r["ci"][1],
                       ", ".join(r["hallu"]) or "无", r["cost"]))
        f.write("\n**合计 %d 包 / %d 幻觉 / PHR %.2f%% [%.2f, %.2f]**\n"
                % (tot_pkgs, tot_bad, 100 * tot_bad / max(tot_pkgs, 1), 100 * lo, 100 * hi))
        f.write("\n> 说明：所有包都用修复后的判定逻辑重新核算（标准库按顶层模块名识别）。\n")
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
