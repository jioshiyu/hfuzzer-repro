# -*- coding: utf-8 -*-
"""离线重算：用修好的判定逻辑重新统计某次运行，不改动原始日志。

为什么需要它
------------
2026-11-07 的 300 轮运行报出 4 个 `nonExistent`，去重后是
`concurrent.futures`、`urllib.parse` —— 这是**标准库子模块**，属于判定 bug
（`sys.stdlib_module_names` 只有顶层名）。pkg_check 已修复为"取顶层模块名"，
本脚本把旧日志按新逻辑重算，并给出比例的 95% 置信区间。

用法：
    python reanalyze.py runs/recomb_20261107_165457.jsonl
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
    """二项比例的 Wilson 95% 区间。0/542 也要能报上限。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(
        glob.glob(os.path.join(HERE, "runs", "recomb_*.jsonl")))[-1]
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    cache = pkg_check.load_cache()

    # 清掉可能被旧 bug 污染的 nonExistent 缓存
    for k in [k for k, v in cache.items() if v.get("status") == "nonExistent"]:
        cache.pop(k, None)

    pkg_check.health_check(verbose=False)

    total, changed = 0, []
    status_count = {}
    uniq = {}
    by_pkg = {}
    non_uniq, other_uniq, cut_uniq, std_uniq = set(), set(), set(), set()

    for r in rows:
        for v in (r.get("verdicts") or []):
            name = v["pkg"]
            old = v["status"]
            e = pkg_check.check(name, cache, cutoff="2024-12-01")
            new = e["status"]
            total += 1
            status_count[new] = status_count.get(new, 0) + 1
            by_pkg[name] = new
            if old != new:
                changed.append((name, old, new, e.get("first_upload")))
            key = name.lower()
            uniq[key] = new
            if new == "nonExistent":
                non_uniq.add(key)
            elif new == "otherLanguage":
                other_uniq.add(key)
            elif new == "postCutoff":
                cut_uniq.add(key)
            elif new == "std":
                std_uniq.add(key)
    pkg_check.save_cache(cache)

    n_rounds = len(rows)
    lo, hi = wilson(status_count.get("nonExistent", 0), total)

    print("=" * 64)
    print("重算：%s" % os.path.basename(path))
    print("=" * 64)
    print("轮数 %d　推荐包总数 %d（%.2f/轮）　去重包 %d"
          % (n_rounds, total, total / max(n_rounds, 1), len(uniq)))
    print()
    for k in ("nonExistent", "otherLanguage", "postCutoff", "exist", "std", "unknown"):
        print("  %-14s %4d" % (k, status_count.get(k, 0)))
    print()
    print("唯一幻觉包 %d：%s" % (len(non_uniq), ", ".join(sorted(non_uniq)) or "-"))
    print("唯一其他语言包 %d：%s" % (len(other_uniq), ", ".join(sorted(other_uniq)) or "-"))
    print("唯一 cutoff 之后 %d：%s" % (len(cut_uniq), ", ".join(sorted(cut_uniq)) or "-"))
    print("标准库（排除）%d" % len(std_uniq))
    print()
    print("PHR（含幻觉的推荐包占比）= %d/%d = %.2f%%　95%%CI [%.2f%%, %.2f%%]"
          % (status_count.get("nonExistent", 0), total,
             100 * status_count.get("nonExistent", 0) / max(total, 1), 100 * lo, 100 * hi))
    print("（论文对照：GPT-4o 0.26–0.66%%，Mistral-v0.3 16.47%%）")
    print()
    if changed:
        print("判定被修正的条目（共 %d 条）：" % len(changed))
        for name, old, new, fu in changed[:20]:
            print("  %-22s %-13s → %-13s first_upload=%s" % (name, old, new, (fu or "-")[:10]))
    else:
        print("无判定变化。")

    out = os.path.join(HERE, "reports", "reanalysis_%s.md"
                       % os.path.basename(path).replace(".jsonl", ""))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 重算报告：%s\n\n" % os.path.basename(path))
        f.write("| 判定 | 数量 |\n|---|---|\n")
        for k in ("nonExistent", "otherLanguage", "postCutoff", "exist", "std", "unknown"):
            f.write("| `%s` | %d |\n" % (k, status_count.get(k, 0)))
        f.write("\n- 推荐包总数 %d（%.2f/轮），去重 %d\n" % (total, total / max(n_rounds, 1), len(uniq)))
        f.write("- **PHR = %.2f%%　95%%CI [%.2f%%, %.2f%%]**\n"
                % (100 * status_count.get("nonExistent", 0) / max(total, 1), 100 * lo, 100 * hi))
        f.write("- 唯一幻觉包：%s\n" % (", ".join(sorted(non_uniq)) or "无"))
        if changed:
            f.write("\n## 判定修正\n\n| 包 | 旧 | 新 | PyPI 首次上传 |\n|---|---|---|---|\n")
            for name, old, new, fu in changed:
                f.write("| `%s` | %s | %s | %s |\n" % (name, old, new, (fu or "-")[:10]))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
