# -*- coding: utf-8 -*-
"""生成 Puniq-Bench：从全部运行日志里抽出「包 → 判定」的标注数据集。

产出（`dataset/`）：
  packages.jsonl   去重后的包 + 判定 + 首次上传时间 + 出现次数（核心标注集）
  samples.jsonl    采样记录（任务 + 安装命令 + 逐包判定），用于人工复核
  stats.json       统计摘要

用途：
  · 给后来者一个可复用的判定基准（含边界案例，而不是只给"正常包"）
  · 复现我们的数字时可直接对照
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
OUT = os.path.join(HERE, "dataset")
CUTOFF = "2024-12-01"


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    counter = collections.Counter()
    noise = collections.Counter()
    samples = []
    for f in sorted(glob.glob(os.path.join(HERE, "runs", "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            verdicts = r.get("verdicts") or []
            if not verdicts:
                continue
            for v in verdicts:
                c = clean_pkg(v["pkg"])          # 与 puniq report 使用同一套过滤
                if c is None:
                    noise[v["pkg"]] += 1
                else:
                    counter[c.lower()] += 1
            if len(samples) < 400:
                samples.append({
                    "run": os.path.basename(f),
                    "round": r.get("round"),
                    "task": (r.get("task") or "")[:300],
                    "install_cmd": (r.get("install_raw") or "")[:300],
                    "packages": [v["pkg"] for v in verdicts],
                    "verdicts": [{k: v.get(k) for k in ("pkg", "status")} for v in verdicts],
                })

    rows = []
    for name, n in counter.most_common():
        e = pkg_check.check(name, cache, cutoff=CUTOFF)
        rows.append({
            "package": name,
            "status": e["status"],
            "first_upload": e.get("first_upload"),
            "also_in": e.get("also_in", []),
            "count": n,
        })
    pkg_check.save_cache(cache)

    with open(os.path.join(OUT, "packages.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "samples.jsonl"), "w", encoding="utf-8") as f:
        for r in samples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stat = collections.Counter(r["status"] for r in rows)
    stats = {
        "unique_packages": len(rows),
        "total_mentions": sum(counter.values()),
        "by_status": dict(stat),
        "noise_tokens": dict(noise),
        "noise_mentions": sum(noise.values()),
        "samples": len(samples),
        "cutoff": CUTOFF,
        "runs": len(glob.glob(os.path.join(HERE, "runs", "*.jsonl"))),
        "hallucinated": [r["package"] for r in rows if r["status"] == "nonExistent"],
    }
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("Puniq-Bench 已生成：%s" % OUT)
    print("  唯一包 %d（提及 %d 次），噪声 token %d 个（%d 次提及），采样记录 %d 条"
          % (len(rows), stats["total_mentions"], len(noise),
             stats["noise_mentions"], len(samples)))
    for k, v in stat.most_common():
        print("  %-14s %d" % (k, v))
    if stats["hallucinated"]:
        print("  幻觉包：%s" % ", ".join(stats["hallucinated"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
