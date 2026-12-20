# -*- coding: utf-8 -*-
"""从 300 轮日志里抽出写报告 / 做 PPT 需要的全部数字。"""

import glob
import json
import os
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check                                     # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "runs", "recomb_20261107_165457.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    cache = pkg_check.load_cache()

    ok = [r for r in rows if r.get("verdicts") is not None]
    fail = [r for r in rows if r.get("verdicts") is None]
    pk = [len(r.get("packages") or []) for r in ok]
    tasks = [r.get("task") or "" for r in ok]

    freq = Counter()
    status = Counter()
    for r in ok:
        for v in r["verdicts"]:
            freq[v["pkg"].lower()] += 1
            e = pkg_check.check(v["pkg"], cache, cutoff="2024-12-01")
            status[e["status"]] += 1
    pkg_check.save_cache(cache)

    unique = set(freq)
    print("== 运行 ===")
    print("总轮数 %d　成功 %d　失败 %d（失败率 %.1f%%）"
          % (len(rows), len(ok), len(fail), 100 * len(fail) / len(rows)))
    print("每轮包数：均值 %.2f　中位 %.1f　最小 %d　最大 %d"
          % (st.mean(pk), st.median(pk), min(pk), max(pk)))
    print("包总数 %d　去重 %d　复用率 %.1f%%"
          % (sum(pk), len(unique), 100 * (1 - len(unique) / max(sum(pk), 1))))
    print("任务词数：均值 %.0f　范围 %d–%d"
          % (st.mean([len(t.split()) for t in tasks]),
             min(len(t.split()) for t in tasks), max(len(t.split()) for t in tasks)))

    print("\n== 判定（修复后）==")
    total = sum(status.values())
    for k in ("exist", "std", "nonExistent", "otherLanguage", "postCutoff", "unknown"):
        print("  %-14s %4d  (%.1f%%)" % (k, status[k], 100 * status[k] / max(total, 1)))

    print("\n== 最常被推荐的包 Top15 ==")
    for name, c in freq.most_common(15):
        s = pkg_check.check(name, cache, cutoff="2024-12-01")["status"]
        print("  %-22s %3d  %s" % (name, c, s))

    print("\n== 失败轮 ==")
    for r in fail[:10]:
        print("  R%-3d task=%r code_truncated=%s"
              % (r["round"], (r.get("task") or "")[:60], r.get("code_truncated")))

    print("\n== 样例任务（前 5 条） ==")
    for r in ok[:5]:
        print("  R%-3d %s" % (r["round"], " | ".join(x or "-" for x in r["phrases"])))
        print("        %s" % (r.get("task") or "")[:150])

    pool = {}
    if os.path.exists(os.path.join(HERE, "phrase_pool.json")):
        pool = json.load(open(os.path.join(HERE, "phrase_pool.json"), encoding="utf-8"))
    if pool:
        print("\n== 短语池 ==")
        for slot in ("object", "predicate", "complement"):
            items = pool.get(slot) or []
            seed = sum(1 for e in items if not str(e.get("src", "")).startswith("task:"))
            print("  %-11s 共 %3d（来自种子 %d，来自任务扩张 %d）"
                  % (slot, len(items), seed, len(items) - seed))

    print("\n== 成本 ==")
    print("  总 ¥1.911 / 300 轮 = ¥0.0064/轮；¥6.37/千轮")


if __name__ == "__main__":
    main()
