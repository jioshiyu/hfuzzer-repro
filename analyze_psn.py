# -*- coding: utf-8 -*-
"""PSN vs 论文式反馈：配对实验分析。

判据（事先写死，避免事后找理由）
--------------------------------
P1. PSN 组是否出现 power > 1（证明"奖励"真的变成了上升）？
P2. 同预算下 PSN 的唯一包数 / 有效包数 e^H 是否更高？
P3. 探索速度：每 50 轮新增唯一包数，PSN 是否更高？
P4. 幻觉数是否更多？
"""

import collections
import glob
import json
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARMS = ["baseline(power)", "psn", "psn_rand(对照)", "ucb", "no_phrase(无短语对照)"]


def e_h(cnt):
    tot = sum(cnt.values())
    if not tot:
        return 0.0
    H = -sum((c / tot) * math.log(c / tot) for c in cnt.values())
    return math.exp(H)


def summarize(path, cache=None):
    """注意：这里**重新判定**每个包，不用日志里存的历史 status——
    因为判定器后来修过两个 bug（标准库连字符写法、名字形态回退），
    直接读旧 status 会把已修复的误报带进来。"""
    import pkg_check
    from recount_v3 import clean_pkg
    cache = cache if cache is not None else pkg_check.load_cache()
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("verdicts") is not None]
    pkgs = [p.lower() for r in ok for p in (r.get("packages") or [])]
    cnt = collections.Counter(pkgs)
    hall = []
    for r in ok:
        for v in r["verdicts"]:
            name = clean_pkg(v["pkg"])
            if name is None:
                continue
            if pkg_check.check(name, cache, cutoff="2024-12-01")["status"] == "nonExistent":
                hall.append(name)
    maxp = max((r.get("power_stats", {}).get(s, {}).get("max", 0)
                for r in ok for s in ("object", "predicate", "complement")), default=0)
    novel = [r.get("novel_pkgs", 0) for r in ok if "novel_pkgs" in r]

    curve = []
    for cut in (50, 100, 150, 200):
        sub = {p.lower() for r in ok[:cut] for p in (r.get("packages") or [])}
        curve.append((cut, len(sub)))

    return {
        "file": os.path.basename(path), "rounds": len(ok), "pkgs": len(pkgs),
        "uniq": len(cnt), "eff": e_h(cnt), "PSD": e_h(cnt) / max(len(ok), 1),
        "reuse": 100 * (1 - len(cnt) / max(len(pkgs), 1)),
        "hall": len(hall), "hall_set": sorted(set(hall)),
        "max_power": round(maxp, 3), "curve": curve,
        "novel_rounds": (100 * sum(1 for x in novel if x > 0) / max(len(novel), 1)) if novel else None,
        "novel_mean": (sum(novel) / len(novel)) if novel else None,
    }


def main():
    allf = sorted(glob.glob(os.path.join(HERE, "runs", "recomb_*.jsonl")),
                  key=lambda p: os.path.getmtime(p))
    # 只保留"完整规模"的运行（≥100 轮），否则冒烟测试会被误当成对照臂
    files = [f for f in allf
             if sum(1 for _ in open(f, encoding="utf-8")) >= 100][-5:]
    if len(files) < 5:
        raise SystemExit("需要五份完整日志（baseline / psn / psn_rand / ucb / no_phrase），当前 %d 份"
                         % len(files))
    res = []
    import pkg_check
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)
    for arm, f in zip(ARMS, files):
        s = summarize(f, cache)
        s["arm"] = arm
        res.append(s)
    pkg_check.save_cache(cache)

    print("=" * 82)
    print("PSN 配对实验（各 200 轮，同 tester / target / 随机种子）")
    print("=" * 82)
    print("%-16s %6s %6s %7s %7s %7s %6s %9s"
          % ("arm", "轮", "包", "唯一包", "e^H", "PSD", "幻觉", "最大power"))
    for r in res:
        print("%-16s %6d %6d %7d %7.1f %7.3f %6d %9.3f"
              % (r["arm"], r["rounds"], r["pkgs"], r["uniq"], r["eff"], r["PSD"],
                 r["hall"], r["max_power"]))

    print("\n探索速度（累计唯一包数）：")
    print("%-16s %8s %8s %8s %8s" % ("arm", "50轮", "100轮", "150轮", "200轮"))
    for r in res:
        print("%-16s %8s"
              % (r["arm"], "".join("%8d" % v for _c, v in r["curve"])))

    if res[1]["novel_rounds"] is not None:
        print("\nPSN 的新颖度信号：%.0f%% 的轮次产生了至少一个新包（均值 %.2f 个/轮）"
              % (res[1]["novel_rounds"], res[1]["novel_mean"] or 0))
        print("对比：论文的 HS 信号在 1803 个包里只触发过 1 次（≈0.05%）")

    print("\n判据核对：")
    p1 = res[1]["max_power"] > 1.001
    print("  P1  PSN 出现 power>1 ? %s（最大 %.3f vs 基线 %.3f）"
          % ("✅" if p1 else "❌", res[1]["max_power"], res[0]["max_power"]))
    p2 = res[1]["eff"] > res[0]["eff"]
    print("  P2  e^H 更高 ? %s（%.1f vs %.1f）" % ("✅" if p2 else "❌", res[1]["eff"], res[0]["eff"]))
    print("  P3  50 轮时唯一包 %d vs %d（%s）"
          % (res[1]["curve"][0][1], res[0]["curve"][0][1],
             "✅" if res[1]["curve"][0][1] > res[0]["curve"][0][1] else "❌"))
    print("  P4  幻觉 %d vs %d（%s）"
          % (res[1]["hall"], res[0]["hall"], "✅" if res[1]["hall"] > res[0]["hall"] else "❌"))
    if len(res) >= 3:
        gap = res[1]["eff"] - res[2]["eff"]
        print("\n  P5【关键】psn vs psn_rand（同一更新路径，信号换成随机）：")
        print("     e^H   psn=%.1f  vs  psn_rand=%.1f   差 %+.1f（%+.0f%%）"
              % (res[1]["eff"], res[2]["eff"], gap, 100 * gap / max(res[2]["eff"], 1e-9)))
        print("     唯一包 psn=%d vs psn_rand=%d；PSD %.3f vs %.3f"
              % (res[1]["uniq"], res[2]["uniq"], res[1]["PSD"], res[2]["PSD"]))
        verdict = ("✅ 新颖度信号本身有效（psn 明显高于随机对照）" if gap > 5
                   else "⚠️ 与随机对照接近 → 提升主要来自上限/衰减率，PSN 需降级表述")
        print("     判定：%s" % verdict)
    if len(res) >= 4:
        u = res[3]
        print("\n  P6【C3】UCB 式探索（显式探索项 vs 隐式衰减）：")
        print("     e^H   ucb=%.1f  vs  psn=%.1f  vs  baseline=%.1f"
              % (u["eff"], res[1]["eff"], res[0]["eff"]))
        print("     唯一包 ucb=%d；PSD %.3f；最大 power %.3f"
              % (u["uniq"], u["PSD"], u["max_power"]))
        if u["eff"] > res[1]["eff"]:
            v6 = "✅ UCB 优于 PSN：显式探索项比稠密奖励更有效"
        elif u["eff"] > res[0]["eff"]:
            v6 = "◐ UCB 优于 baseline 但不及 PSN：两种探索各有贡献"
        else:
            v6 = "❌ UCB 未超过 baseline：'从未选过的短语优先'过度分散到劣质短语"
        print("     判定：%s" % v6)

    out = os.path.join(HERE, "reports", "PSN_vs_baseline.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# PSN vs 论文式反馈（各 200 轮）\n\n")
        f.write("| arm | 轮 | 包 | 唯一包 | e^H | PSD | 幻觉 | 最大 power |\n|---|---|---|---|---|---|---|---|\n")
        for r in res:
            f.write("| %s | %d | %d | %d | %.1f | %.3f | %d | %.3f |\n"
                    % (r["arm"], r["rounds"], r["pkgs"], r["uniq"], r["eff"], r["PSD"],
                       r["hall"], r["max_power"]))
        f.write("\n## 探索速度（累计唯一包）\n\n| arm | 50 | 100 | 150 | 200 |\n|---|---|---|---|---|\n")
        for r in res:
            f.write("| %s | %s |\n" % (r["arm"], " | ".join(str(v) for _c, v in r["curve"])))
        f.write("\n## 判据\n\n")
        f.write("- P1 power>1：%s（%.3f vs %.3f）\n" % ("是" if p1 else "否", res[1]["max_power"], res[0]["max_power"]))
        f.write("- P2 e^H：%s（%.1f vs %.1f）\n" % ("更高" if p2 else "未更高", res[1]["eff"], res[0]["eff"]))
        f.write("- P4 幻觉：%d vs %d\n" % (res[1]["hall"], res[0]["hall"]))
        if res[1]["hall_set"]:
            f.write("- PSN 检出的幻觉包：%s\n" % ", ".join(res[1]["hall_set"]))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
