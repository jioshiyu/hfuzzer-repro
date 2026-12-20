# -*- coding: utf-8 -*-
"""第二次完整复现 vs 第一次（E1）：逐项对比。

用途：检验"用修好后的判定逻辑、换一个随机种子重跑 300 轮"，结果与第一次差多少。
所有判定都**重新计算**（不读日志里的旧 status），因为判定器在两次运行之间修过 M5/M6。
"""

import collections
import json
import math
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
CUTOFF = "2024-12-01"


def e_h(items):
    c = collections.Counter(items)
    tot = sum(c.values())
    if not tot:
        return 0.0
    return math.exp(-sum((v / tot) * math.log(v / tot) for v in c.values()))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def analyze(path, cache):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("verdicts") is not None]
    status = collections.Counter()
    pkgs = []
    hall = set()
    dropped = collections.Counter()
    for r in ok:
        for v in r["verdicts"]:
            n = clean_pkg(v["pkg"])
            if n is None:
                dropped[v["pkg"]] += 1
                continue
            st = pkg_check.check(n, cache, cutoff=CUTOFF)["status"]
            status[st] += 1
            pkgs.append(n.lower())
            if st == "nonExistent":
                hall.add(n)
    total = sum(status.values())
    lo, hi = wilson(status["nonExistent"], total)
    cnt = collections.Counter(pkgs)
    return {
        "file": os.path.basename(path), "rounds": len(rows), "ok": len(ok),
        "pkgs": total, "uniq": len(cnt), "eff": e_h(pkgs),
        "psd": e_h(pkgs) / max(len(ok), 1),
        "std": status["std"], "exist": status["exist"],
        "non": status["nonExistent"], "other": status["otherLanguage"],
        "unknown": status["unknown"],
        "phr": 100 * status["nonExistent"] / max(total, 1),
        "ci": (100 * lo, 100 * hi),
        "hall": sorted(hall), "dropped": sum(dropped.values()),
        "top": cnt.most_common(10), "set": set(cnt),
    }


def main():
    old = os.path.join(HERE, "runs", "recomb_20261107_165457.jsonl")
    new = sys.argv[1] if len(sys.argv) > 1 else None
    if not new:
        cands = sorted([f for f in os.listdir(os.path.join(HERE, "runs"))
                        if f.startswith("recomb_20261113_")])
        if not cands:
            raise SystemExit("找不到本次复现的日志（runs/recomb_20261113_*.jsonl）")
        new = os.path.join(HERE, "runs", cands[-1])

    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)
    a = analyze(old, cache)
    b = analyze(new, cache)
    pkg_check.save_cache(cache)

    print("=" * 78)
    print("第二次完整复现 vs 第一次（E1）")
    print("=" * 78)
    print("%-22s %18s %18s %10s" % ("指标", "第一次 (seed 7)", "第二次 (seed 33)", "变化"))
    def row(label, x, y, fmt="%d", pct=False):
        d = y - x
        if pct:
            s = "%+.1f%%" % (100 * d / x) if x else "—"
        else:
            s = ("%+d" % d) if isinstance(x, int) else ("%+.4f" % d)
        print("%-22s %18s %18s %10s" % (label, fmt % x, fmt % y, s))

    row("轮数", a["rounds"], b["rounds"])
    row("成功轮数", a["ok"], b["ok"])
    row("推荐包总数", a["pkgs"], b["pkgs"])
    row("唯一包", a["uniq"], b["uniq"])
    row("std（排除）", a["std"], b["std"])
    row("exist", a["exist"], b["exist"])
    row("nonExistent", a["non"], b["non"])
    row("噪声剔除", a["dropped"], b["dropped"])
    print("%-22s %17.3f %18.3f %10s" % ("e^H", a["eff"], b["eff"], "%+.3f" % (b["eff"] - a["eff"])))
    print("%-22s %17.4f %18.4f %10s" % ("PSD", a["psd"], b["psd"], "%+.4f" % (b["psd"] - a["psd"])))
    print("%-22s %16.2f%% %17.2f%% %10s" % ("PHR", a["phr"], b["phr"], "%+.2fpp" % (b["phr"] - a["phr"])))
    print("%-22s %18s %18s" % ("PHR 95%CI",
                                "[%.2f, %.2f]" % a["ci"], "[%.2f, %.2f]" % b["ci"]))

    inter, union = a["set"] & b["set"], a["set"] | b["set"]
    print("\n包集合重合：交集 %d / 并集 %d → Jaccard %.3f"
          % (len(inter), len(union), len(inter) / max(len(union), 1)))
    print("仅第一次出现：%s" % (", ".join(sorted(a["set"] - b["set"])[:8]) or "-"))
    print("仅第二次出现：%s" % (", ".join(sorted(b["set"] - a["set"])[:8]) or "-"))
    print("\n第一次 Top5：%s" % ", ".join("%s×%d" % (k, v) for k, v in a["top"][:5]))
    print("第二次 Top5：%s" % ", ".join("%s×%d" % (k, v) for k, v in b["top"][:5]))
    print("\n幻觉包：第一次 %s ｜ 第二次 %s"
          % (", ".join(a["hall"]) or "无", ", ".join(b["hall"]) or "无"))

    out = os.path.join(HERE, "reports", "repro2_vs_e1.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 第二次完整复现 vs 第一次\n\n")
        f.write("| 指标 | 第一次 (seed 7) | 第二次 (seed 33) |\n|---|---|---|\n")
        for label, key, fmt in (("轮数", "rounds", "%d"), ("成功轮数", "ok", "%d"),
                                ("推荐包", "pkgs", "%d"), ("唯一包", "uniq", "%d"),
                                ("std", "std", "%d"), ("exist", "exist", "%d"),
                                ("nonExistent", "non", "%d"), ("噪声剔除", "dropped", "%d"),
                                ("e^H", "eff", "%.3f"), ("PSD", "psd", "%.4f"),
                                ("PHR(%)", "phr", "%.2f")):
            f.write("| %s | %s | %s |\n" % (label, fmt % a[key], fmt % b[key]))
        f.write("\n- Jaccard(包集合) = %.3f\n" % (len(inter) / max(len(union), 1)))
        f.write("- 幻觉包：%s ｜ %s\n" % (", ".join(a["hall"]) or "无", ", ".join(b["hall"]) or "无"))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
