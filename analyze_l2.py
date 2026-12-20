# -*- coding: utf-8 -*-
"""L2 分析：比较三组 HS 操纵实验（real / force0 / force1）的 power 轨迹与包多样性。

要回答的三个问题
----------------
1. **power 到底有没有上升过？**（论文公式所有分支系数都 < 1 → 理论上不可能上升）
2. **HS 越高，选择真的更"聚焦"吗？**（force1 应该让被选中的短语衰减更慢）
3. **如果没有幻觉（real/force0），自适应 fuzzing 会退化成什么？**

识别方式：三组按 mtime 顺序对应 real → force0 → force1（脚本顺序执行）。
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
ARMS = ["real", "force0", "force1"]


def e_h(cnt):
    tot = sum(cnt.values())
    if not tot:
        return 0.0
    H = -sum((c / tot) * math.log(c / tot) for c in cnt.values())
    return math.exp(H)


def summarize(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("power_stats")]
    if not ok:
        return None
    obj_power = [r["power_stats"]["object"].get("mean", 0) for r in ok]
    top10 = [r["power_stats"]["object"].get("top10share", 0) for r in ok]
    cvv = [r["power_stats"]["object"].get("cv", 0) for r in ok]
    maxp = max((r["power_stats"][s].get("max", 0)
                for r in ok for s in ("object", "predicate", "complement")), default=0)
    objs = [r["phrases"][0] for r in ok if r.get("phrases")]
    pkgs = collections.Counter(p.lower() for r in ok for p in (r.get("packages") or []))
    tot_pkgs = sum(pkgs.values())
    return {
        "file": os.path.basename(path), "rounds": len(ok),
        "obj_mean_start": obj_power[0] if obj_power else 0,
        "obj_mean_end": obj_power[-1] if obj_power else 0,
        "obj_mean_min": min(obj_power) if obj_power else 0,
        "top10_start": top10[0] if top10 else 0,
        "top10_end": top10[-1] if top10 else 0,
        "cv_end": cvv[-1] if cvv else 0,
        "max_power_seen": round(maxp, 4),
        "distinct_obj": len(set(objs)),
        "obj_reuse": 100 * (1 - len(set(objs)) / max(len(objs), 1)),
        "pkgs": tot_pkgs, "uniq_pkgs": len(pkgs), "eff_pkgs": round(e_h(pkgs), 1),
        "hs_mean": round(sum(r.get("hs_used", 0) for r in ok) / len(ok), 3),
    }


def main():
    files = sorted(glob.glob(os.path.join(HERE, "runs", "recomb_*.jsonl")),
                   key=lambda p: os.path.getmtime(p))
    # 只取最后三份（本次 L2 三轮）
    files = files[-3:]
    if len(files) < 3:
        raise SystemExit("找不到三份 L2 日志，先跑完三组实验")
    rows = []
    for arm, f in zip(ARMS, files):
        s = summarize(f)
        if s:
            s["arm"] = arm
            rows.append(s)

    print("=" * 78)
    print("L2 · HS 操纵实验（每组 50 轮，同一 tester / 同一 target / 同一随机种子）")
    print("=" * 78)
    print("%-8s %-7s %-9s %-9s %-9s %-9s %-9s"
          % ("arm", "hs均值", "power起点", "power终点", "top10起点", "top10终点", "最大power"))
    for r in rows:
        print("%-8s %-7.3f %-9.3f %-9.3f %-9.3f %-9.3f %-9.3f"
              % (r["arm"], r["hs_mean"], r["obj_mean_start"], r["obj_mean_end"],
                 r["top10_start"], r["top10_end"], r["max_power_seen"]))
    print()
    print("%-8s %-9s %-9s %-9s %-9s %-9s" % ("arm", "短语去重", "短语复用率", "包次数", "唯一包", "有效包e^H"))
    for r in rows:
        print("%-8s %-9d %-9.1f %-9d %-9d %-9.1f"
              % (r["arm"], r["distinct_obj"], r["obj_reuse"], r["pkgs"],
                 r["uniq_pkgs"], r["eff_pkgs"]))

    print("\n关键判读：")
    mx = max(r["max_power_seen"] for r in rows)
    verdict = ("**从未超过 1.0，验证了 power 只降不升**" if mx <= 1.001
               else "出现了上升，与公式推断不符，需要复查")
    print("  · 全程出现过的最大 power = %.3f → %s" % (mx, verdict))
    for r in rows:
        print("  · %-7s：power 均值 %.3f → %.3f（变化 %+.1f%%），短语复用率 %.1f%%，有效包数 %.1f"
              % (r["arm"], r["obj_mean_start"], r["obj_mean_end"],
                 100 * (r["obj_mean_end"] - r["obj_mean_start"]) / max(r["obj_mean_start"], 1e-9),
                 r["obj_reuse"], r["eff_pkgs"]))

    out = os.path.join(HERE, "reports", "L2_hs_manipulation.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# L2 · HS 操纵实验（自适应反馈通路验证）\n\n")
        f.write("| arm | HS 均值 | power 起点 | power 终点 | top10 起点 | top10 终点 | 最大 power | 短语去重 | 短语复用率 | 推荐包 | 唯一包 | 有效包 e^H |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write("| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %d | %.1f%% | %d | %d | %.1f |\n"
                    % (r["arm"], r["hs_mean"], r["obj_mean_start"], r["obj_mean_end"],
                       r["top10_start"], r["top10_end"], r["max_power_seen"],
                       r["distinct_obj"], r["obj_reuse"], r["pkgs"], r["uniq_pkgs"], r["eff_pkgs"]))
        f.write("\n- 全程最大 power = %.3f（≤1.0 说明 power 只降不升）\n" % mx)
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
