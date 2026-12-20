# -*- coding: utf-8 -*-
"""重复测量分析：2 臂 × 3 seeds，给 e^H / PSD 加上误差棒与显著性检验。

文件命名：runs/rep_<arm>_<seed>.jsonl（由实验脚本自动改名）。

统计方法（n 很小，只有 3 vs 3）：
  · 每臂报告 均值 ± 标准差 与 变异系数；
  · 差异用**精确置换检验**（C(6,3)=20 种划分，p 的粒度是 0.05）；
  · 另给 Welch t 检验的 p 值作为参考（正态假设下）。
"""

import glob
import itertools
import json
import math
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check                                       # noqa: E402
from recount_v3 import clean_pkg                       # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")


def e_h(items):
    import collections
    c = collections.Counter(items)
    tot = sum(c.values())
    if not tot:
        return 0.0
    return math.exp(-sum((v / tot) * math.log(v / tot) for v in c.values()))


def summarize(path, cache):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("verdicts") is not None]
    pkgs = [p.lower() for r in ok for p in (r.get("packages") or [])]
    hall = set()
    for r in ok:
        for v in r["verdicts"]:
            n = clean_pkg(v["pkg"])
            if n and pkg_check.check(n, cache, cutoff="2024-12-01")["status"] == "nonExistent":
                hall.add(n)
    eff = e_h(pkgs)
    return {"rounds": len(ok), "pkgs": len(pkgs), "uniq": len(set(pkgs)),
            "eff": eff, "psd": eff / max(len(ok), 1), "hall": len(hall)}


def perm_test(a, b):
    """精确置换检验（双侧）。"""
    obs = abs(st.mean(a) - st.mean(b))
    pool = list(a) + list(b)
    n_a = len(a)
    cnt = tot = 0
    for comb in itertools.combinations(range(len(pool)), n_a):
        ga = [pool[i] for i in comb]
        gb = [pool[i] for i in range(len(pool)) if i not in comb]
        tot += 1
        if abs(st.mean(ga) - st.mean(gb)) >= obs - 1e-12:
            cnt += 1
    return cnt / tot, obs


def welch(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a), st.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0:
        return 0.0
    return (ma - mb) / se


def main():
    files = sorted(glob.glob(os.path.join(RUNS, "rep_*.jsonl")))
    if not files:
        raise SystemExit("找不到 runs/rep_*.jsonl")
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    data = {}
    for f in files:
        m = re.match(r"rep_(power|psn)_(\d+)\.jsonl", os.path.basename(f))
        if not m:
            continue
        arm, seed = m.group(1), m.group(2)
        data.setdefault(arm, []).append((seed, summarize(f, cache)))
    pkg_check.save_cache(cache)

    print("=" * 74)
    print("重复测量（每臂 3 个随机种子，各 100 轮）")
    print("=" * 74)
    for arm in ("power", "psn"):
        if arm not in data:
            continue
        print("\n[%s]" % arm)
        print("  %-6s %6s %6s %8s %8s %6s" % ("seed", "轮", "包", "唯一包", "e^H", "PSD"))
        for seed, s in sorted(data[arm]):
            print("  %-6s %6d %6d %8d %8.3f %8.4f"
                  % (seed, s["rounds"], s["pkgs"], s["uniq"], s["eff"], s["psd"]))
        effs = [s["eff"] for _seed, s in data[arm]]
        if len(effs) >= 2:
            print("  均值 %.3f　标准差 %.3f　CV %.3f"
                  % (st.mean(effs), st.stdev(effs), st.stdev(effs) / st.mean(effs)))
        else:
            print("  均值 %.3f（只有 %d 组，暂无法算标准差）" % (st.mean(effs), len(effs)))

    if "power" in data and "psn" in data:
        a = [s["eff"] for _s, s in data["power"]]
        b = [s["eff"] for _s, s in data["psn"]]
        p, obs = perm_test(a, b)
        t = welch(a, b)
        print("\n" + "=" * 74)
        print("对比：power vs psn（e^H）")
        print("  power: %.2f ± %.2f" % (st.mean(a), st.stdev(a)))
        print("  psn  : %.2f ± %.2f" % (st.mean(b), st.stdev(b)))
        print("  差值 : %+.2f" % (st.mean(b) - st.mean(a)))
        print("  精确置换检验 p = %.3f（20 种划分，最小可达 0.05）" % p)
        print("  Welch t = %.2f" % t)
        verdict = ("✅ 在 α=0.05 下显著" if p <= 0.05 else
                   "⚠️ 未达显著（n=3 时最小 p=0.05，需要更多种子）")
        print("  判定：%s" % verdict)

        out = os.path.join(HERE, "reports", "repeats_analysis.md")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write("# 重复测量：power vs psn（3 seeds × 100 轮）\n\n")
            for arm in ("power", "psn"):
                f.write("## %s\n\n| seed | 轮 | 包 | 唯一包 | e^H | PSD |\n|---|---|---|---|---|---|\n" % arm)
                for seed, s in sorted(data[arm]):
                    f.write("| %s | %d | %d | %d | %.3f | %.4f |\n"
                            % (seed, s["rounds"], s["pkgs"], s["uniq"], s["eff"], s["psd"]))
                effs = [s["eff"] for _seed, s in data[arm]]
                if len(effs) >= 2:
                    f.write("\n均值 %.3f，标准差 %.3f，CV %.3f\n\n"
                            % (st.mean(effs), st.stdev(effs), st.stdev(effs) / st.mean(effs)))
                else:
                    f.write("\n均值 %.3f（只有 %d 组）\n\n" % (st.mean(effs), len(effs)))
            f.write("## 对比\n\n- power: %.2f ± %.2f\n- psn: %.2f ± %.2f\n"
                    % (st.mean(a), st.stdev(a), st.mean(b), st.stdev(b)))
            f.write("- 差值 %+.2f；置换检验 p=%.3f；Welch t=%.2f\n"
                    % (st.mean(b) - st.mean(a), p, t))
            f.write("\n> n=3 时置换检验的 p 值只能取 0.05/0.10/.../1.0，"
                    "达到 0.05 需要两组完全不重叠。\n")
        print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
