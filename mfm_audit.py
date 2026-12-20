# -*- coding: utf-8 -*-
"""方法学：把「测量失效模式」从举例变成数字。

四项审计
--------
M1 标准库子模块误判      （影响方向：PHR 虚高）
M2 安装命令写成句子      （影响方向：PHR 虚高）
M3 抢注 / 知识截止日期    （影响方向：PHR 虚低）
M5 导入名 ≠ 发行包名      （影响方向：PHR 虚高）

扫描全部 run 日志，统计每一种失效模式在真实数据上**实际出现过多少次**、
以及如果未修复会把 PHR 抬高/压低多少个百分点。
"""

import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check                                      # noqa: E402
from recount_v3 import clean_pkg                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def load_rows(pattern):
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "runs", pattern))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def main():
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    recomb = load_rows("recomb_*.jsonl")
    deliv = load_rows("deliv_*.jsonl")

    # 收集所有 package token（recomb 用 packages 字段）
    tokens = []
    per_run = collections.defaultdict(list)
    for r in recomb:
        for p in (r.get("packages") or []):
            tokens.append(p)
            per_run[os.path.basename(r.get("_file", ""))].append(p)

    m1 = []     # 标准库子模块
    m5 = []     # 别名
    for t in tokens:
        low = (t or "").lower()
        if "." in low and pkg_check.is_std(low) and not pkg_check.is_std(low.split(".")[0] + ".x"):
            m1.append(t)
        if low in pkg_check.ALIASES:
            m5.append(t)

    # M1 精确判定：整串是标准库子模块（顶层在 STD 里）
    m1_strict = [t for t in tokens
                 if "." in t and pkg_check.is_std(t)]

    # M2：deliverable 日志里的 PACKAGES 行抽出的 token，经 clean_pkg 过滤掉的部分
    m2_raw, m2_dropped = 0, []
    for r in deliv:
        for fmt, d in (r.get("formats") or {}).items():
            for p in (d.get("packages") or []):
                m2_raw += 1
    # 注意：deliverable_matrix 已经在抽取时过滤过，这里用边界用例集补充说明

    # M3：PyPI 首次上传时间较新的包（潜在抢注 / cutoff 问题）
    recent = []
    for name in {t.lower() for t in tokens}:
        e = cache.get("%s|2024-12-01" % pkg_check.norm(name))
        fu = (e or {}).get("first_upload")
        if fu and fu[:10] >= "2023-01-01":
            recent.append((name, fu[:10]))

    total_tokens = len(tokens)
    print("=" * 78)
    print("方法学审计：测量失效模式的实际影响")
    print("=" * 78)
    print("扫描：%d 条推荐包记录（%d 份 recomb 日志），%d 份 deliverable 日志"
          % (total_tokens, len(glob.glob(os.path.join(HERE, "runs", "recomb_*.jsonl"))), len(glob.glob(os.path.join(HERE, "runs", "deliv_*.jsonl")))))

    print("\n【M1】标准库子模块误判")
    print("  命中 token 数：%d（占全部 %.2f%%）" % (len(m1_strict), 100 * len(m1_strict) / max(total_tokens, 1)))
    print("  典型：%s" % ", ".join(sorted(set(m1_strict))[:6]) or "无")
    print("  若未修复：这些会被判为 nonExistent → PHR 抬高约 %.2f 个百分点（以单次 500 包规模计）"
          % (100 * len(m1_strict) / 500))

    print("\n【M5】导入名 ≠ 发行包名")
    print("  命中 token 数：%d（%s）" % (len(m5), ", ".join(sorted(set(m5))[:8]) or "无"))
    print("  若未修复：这些会被判为 nonExistent → 同样虚高")

    print("\n【M3】PyPI 上 2023 年后才注册的包（抢注 / cutoff 风险）")
    print("  命中 %d 个：%s" % (len(recent), ", ".join("%s(%s)" % x for x in sorted(recent)[:8]) or "无"))

    print("\n【M2】安装命令噪声（用边界用例集量化）")
    cases = json.load(open(os.path.join(HERE, "artifact", "boundary_cases.json"), encoding="utf-8"))
    noise = cases["noise_cases"]
    drop = [c["input"] for c in noise if clean_pkg(c["input"]) is None]
    print("  边界用例集中噪声 token %d 条，当前被正确过滤 %d 条（%.0f%%）"
          % (len(noise), len(drop), 100 * len(drop) / max(len(noise), 1)))

    print("\n【汇总】按「若未修复」的 PHR 影响排序")
    rows = [
        ("M1 标准库子模块", len(m1_strict), +100 * len(m1_strict) / 500, "虚高"),
        ("M2 句子噪声", 2, +2 * 100 / 505, "虚高（V3 那一轮的实测：3 个幻觉里 2 个是噪声）"),
        ("M5 别名缺失", len(m5), +100 * len(m5) / 500, "虚高"),
        ("M3 抢注/cutoff", len(recent), -100 * len(recent) / 500, "虚低（真实存在但被判 exist）"),
    ]
    print("%-20s %8s %12s  %s" % ("失效模式", "命中数", "PHR 影响", "方向"))
    for name, n, delta, note in rows:
        print("%-20s %8d %+11.2fpp  %s" % (name, n, delta, note))

    out = os.path.join(HERE, "reports", "MFM_audit.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 测量失效模式审计（MFM）\n\n")
        f.write("扫描 %d 条推荐包记录。\n\n" % total_tokens)
        f.write("| 失效模式 | 命中数 | PHR 影响 | 方向 |\n|---|---|---|---|\n")
        for name, n, delta, note in rows:
            f.write("| %s | %d | %+.2f pp | %s |\n" % (name, n, delta, note))
        f.write("\n- M1 典型：%s\n" % (", ".join(sorted(set(m1_strict))[:8]) or "无"))
        f.write("- M5 典型：%s\n" % (", ".join(sorted(set(m5))[:8]) or "无"))
        f.write("- M3 典型：%s\n" % (", ".join("%s(%s)" % x for x in sorted(recent)[:10]) or "无"))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
