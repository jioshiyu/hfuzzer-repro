# -*- coding: utf-8 -*-
"""PSD：一个替代 Diversity Index 的无参数多样性指标（L1 的正式化）。

问题
----
论文的 Diversity Index（任务文本 embedding + DBSCAN，DI = 簇数 + 噪声点）在我们的数据上
有两个致命弱点（见 L1）：
  1. ε ≤ 0.3 时 DI ≈ 任务数（退化为计数器）；ε ≥ 0.5 时 DI = 1（全塌）；
  2. 依赖 embedding 模型，**跨模型不可比**。

提出
----
    PSD (Package-Selection Diversity) = e^H / N_tasks

其中 H = -Σ p_i ln p_i 是「被推荐包」分布的 Shannon 熵，p_i 为第 i 个包被推荐的比例。
  · 分子 e^H = 有效包数（Hill number）：等价于"有多少个包在被真正使用"
  · 除以任务数后 = "每个任务平均引入了多少种等效的包选择"

性质（本脚本验证）
------------------
  · 无参数：不需要 embedding / ε / minS；
  · 可区分：DeepSeek-V3 44.1 vs qwen3.7 29.6（DI 区分不出）；
  · 稳定：对任意超参扫描不变（DI 会剧烈波动）。

用法：
    python psd_metric.py
"""

import collections
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diversity_l1 import dbscan_cosine, l2norm, load_cache, metrics_for   # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def shannon_eff(items):
    cnt = collections.Counter(items)
    tot = sum(cnt.values())
    if not tot:
        return 0.0, 0.0, 0
    H = -sum((c / tot) * math.log(c / tot) for c in cnt.values())
    return H, math.exp(H), len(cnt)


def psd_of(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("task")]
    pkgs = [p.lower() for r in ok for p in (r.get("packages") or [])]
    H, eff, uniq = shannon_eff(pkgs)
    n = len(ok)
    return {"file": os.path.basename(path), "tasks": n, "pkgs": len(pkgs),
            "uniq": uniq, "H": H, "eff": eff,
            "PSD": eff / max(n, 1), "reuse": 100 * (1 - uniq / max(len(pkgs), 1))}


def di_stability(path):
    """同一批任务，扫 ε ∈ 0.1..0.9，看 DI 的变异系数；PSD 与之无关。"""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    tasks = [r["task"] for r in rows if r.get("task")]
    cache = load_cache()
    import hashlib
    vecs = [cache[hashlib.md5(t.encode()).hexdigest()] for t in tasks
            if hashlib.md5(t.encode()).hexdigest() in cache]
    if len(vecs) != len(tasks):
        return None
    X = l2norm(np.array(vecs, dtype=np.float64))
    out = []
    for eps in [round(0.1 * i, 1) for i in range(1, 10)]:
        lab = dbscan_cosine(X, eps, 3)
        m = metrics_for(lab)
        out.append((eps, m["DI"]))
    vals = [v for _e, v in out]
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    return {"series": out, "mean": mean, "sd": sd,
            "cv": sd / mean if mean else 0,
            "min": min(vals), "max": max(vals)}


def main():
    files = sorted(glob.glob(os.path.join(HERE, "runs", "recomb_*.jsonl")),
                   key=lambda p: os.path.getmtime(p))
    rows = [psd_of(f) for f in files]

    print("=" * 84)
    print("PSD 指标：在全部运行上的取值（PSD = e^H / 任务数）")
    print("=" * 84)
    print("%-28s %6s %6s %6s %8s %8s %8s"
          % ("运行", "任务", "推荐", "唯一包", "复用率", "e^H", "PSD"))
    for r in sorted(rows, key=lambda x: x["tasks"], reverse=True):
        print("%-28s %6d %6d %6d %7.1f%% %8.1f %8.3f"
              % (r["file"].replace("recomb_", "").replace(".jsonl", ""),
                 r["tasks"], r["pkgs"], r["uniq"], r["reuse"], r["eff"], r["PSD"]))

    # 主对比：qwen3.7(300轮) vs V3(200轮)
    main_files = [os.path.join(HERE, "runs", "recomb_20261107_165457.jsonl"),
                  os.path.join(HERE, "runs", "recomb_20261107_204745.jsonl")]
    print("\n" + "=" * 84)
    print("稳定性检验：同一批任务，DI 随 ε 剧烈变化；PSD 完全不受影响")
    print("=" * 84)
    for f in main_files:
        if not os.path.exists(f):
            continue
        st = di_stability(f)
        if not st:
            continue
        name = "qwen3.7-flash 300 轮" if "165457" in f else "DeepSeek-V3 200 轮"
        p = psd_of(f)
        print("\n%s（%d 个任务）" % (name, p["tasks"]))
        print("  DI 随 ε 的序列：" + "  ".join("%.1f→%d" % (e, d) for e, d in st["series"]))
        print("  DI 统计：均值 %.1f，标准差 %.1f，**变异系数 %.2f**，极差 %d"
              % (st["mean"], st["sd"], st["cv"], st["max"] - st["min"]))
        print("  PSD = %.3f（不依赖任何超参 → 变异系数 0）" % p["PSD"])

    out = os.path.join(HERE, "reports", "PSD_metric.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# PSD：无参数包选择多样性指标\n\n")
        f.write("```\nPSD = e^H / N_tasks,   H = -Σ p_i ln p_i\n```\n\n")
        f.write("| 运行 | 任务 | 推荐 | 唯一包 | 复用率 | e^H | PSD |\n|---|---|---|---|---|---|---|\n")
        for r in sorted(rows, key=lambda x: x["tasks"], reverse=True):
            f.write("| %s | %d | %d | %d | %.1f%% | %.1f | %.3f |\n"
                    % (r["file"], r["tasks"], r["pkgs"], r["uniq"], r["reuse"], r["eff"], r["PSD"]))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
