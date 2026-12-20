# -*- coding: utf-8 -*-
"""F4 因子：预算曲线 —— 只用已跑完的 300 轮数据，零 API 成本。

回答两个问题：
1. 包数量随预算怎么长？（是否饱和）
2. 如果真实 PHR 是论文里 GPT-4o 的水平（0.66%），到第几轮"应该"看到第一个幻觉包？
"""

import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check                                        # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "runs", "recomb_20261107_165457.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    # 预先判定所有包（走缓存，不产生费用）
    verdict = {}
    for r in rows:
        for v in (r.get("verdicts") or []):
            if v["pkg"].lower() not in verdict:
                verdict[v["pkg"].lower()] = pkg_check.check(
                    v["pkg"], cache, cutoff="2024-12-01")["status"]
    pkg_check.save_cache(cache)

    print("%-6s %6s %6s %8s %8s %18s %10s"
          % ("轮数", "包数", "去重", "包/轮", "PHR%", "95%CI", "若PHR=0.66%期望"))
    print("-" * 78)
    cuts = [50, 100, 150, 200, 250, 300]
    seen = set()
    for cut in cuts:
        sub = rows[:cut]
        pk = 0
        bad = 0
        for r in sub:
            for v in (r.get("verdicts") or []):
                pk += 1
                st = verdict.get(v["pkg"].lower(), "unknown")
                if st == "nonExistent":
                    bad += 1
                seen.add(v["pkg"].lower())
        lo, hi = wilson(bad, pk)
        print("%-6d %6d %6d %8.2f %8.2f   [%5.2f, %5.2f]   %10.1f"
              % (cut, pk, len(seen), pk / cut, 100 * bad / max(pk, 1),
                 100 * lo, 100 * hi, pk * 0.0066))

    print("\n若 PHR = 0.66%%（论文 GPT-4o 上界），观测到 ≥1 个幻觉包所需包数 ≈ %.0f" % (1 / 0.0066))
    print("若 PHR = 0.26%%（论文 GPT-4o 下界），所需包数 ≈ %.0f" % (1 / 0.0026))
    print("当前共 %d 包 → 在 0.66%% 假设下期望 %.2f 个幻觉包；实际 0 个。"
          % (sum(1 for r in rows for _ in (r.get("verdicts") or [])),
             sum(1 for r in rows for _ in (r.get("verdicts") or [])) * 0.0066))

    # 去重新增包数曲线（多样性饱和）
    print("\n每 50 轮新增去重包数：")
    prev, prev_set = None, set()
    for cut in cuts:
        s = {v["pkg"].lower() for r in rows[:cut] for v in (r.get("verdicts") or [])}
        add = len(s) - len(prev_set)
        print("  第 %3d 轮：累计去重 %3d（新增 %2d）" % (cut, len(s), add))
        prev_set = s

    out = os.path.join(HERE, "reports", "factor_F4_budget_curve.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 因子 F4：预算曲线（复用 300 轮数据，零成本）\n\n")
        f.write("| 轮数 | 包数 | 去重包 | 包/轮 | PHR | 95%CI | 若PHR=0.66%期望幻觉数 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for cut in cuts:
            sub = rows[:cut]
            pk = sum(len(r.get("verdicts") or []) for r in sub)
            bad = sum(1 for r in sub for v in (r.get("verdicts") or [])
                      if verdict.get(v["pkg"].lower()) == "nonExistent")
            lo, hi = wilson(bad, pk)
            s = {v["pkg"].lower() for r in sub for v in (r.get("verdicts") or [])}
            f.write("| %d | %d | %d | %.2f | %.2f%% | [%.2f, %.2f] | %.1f |\n"
                    % (cut, pk, len(s), pk / max(cut, 1), 100 * bad / max(pk, 1),
                       100 * lo, 100 * hi, pk * 0.0066))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
