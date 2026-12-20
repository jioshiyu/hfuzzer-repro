# -*- coding: utf-8 -*-
"""puniq —— 包幻觉判定与统计的命令行工具。

子命令
------
    puniq check   <pkg...>        判定一个或多个包名
    puniq report  <run.jsonl>     统计一次运行的判定分布 / PHR / PSD
    puniq selftest                跑边界用例（离线，不需要网络）
    puniq bench                   重新生成 dataset/puniq_bench.jsonl

示例
----
    python puniq.py check hyper-h2 h2 cv2 json
    python puniq.py report runs/recomb_20261107_204745.jsonl
    python puniq.py selftest
"""

import argparse
import collections
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pkg_check                                                  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CUTOFF = os.environ.get("PUNIQ_CUTOFF", "2024-12-01")


def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def _e_h(items):
    c = collections.Counter(items)
    tot = sum(c.values())
    if not tot:
        return 0.0
    return math.exp(-sum((v / tot) * math.log(v / tot) for v in c.values()))


def cmd_check(args):
    pkg_check.health_check(verbose=args.verbose)
    cache = pkg_check.load_cache()
    print("%-24s %-14s %-22s %s" % ("输入", "判定", "规范化", "证据"))
    print("-" * 88)
    bad = 0
    for name in args.packages:
        e = pkg_check.check(name, cache, cutoff=args.cutoff)
        if e["status"] in ("nonExistent", "unknown"):
            bad += 1
        print("%-24s %-14s %-22s %s"
              % (name, e["status"], e.get("resolved", "")[:22], e.get("note", "")))
    pkg_check.save_cache(cache)
    return 0 if bad == 0 else 2


def cmd_report(args):
    path = args.path
    if not path:
        files = sorted(glob.glob(os.path.join(HERE, "runs", "*.jsonl")),
                       key=os.path.getmtime)
        if not files:
            raise SystemExit("runs/ 下没有 jsonl，先用 calibrate_recombine.py 跑一次")
        path = files[-1]
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("verdicts") is not None]
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    from recount_v3 import clean_pkg          # 复用同一套噪声过滤，保证口径一致

    cnt = collections.Counter()
    pkgs = []
    hall = set()
    dropped = collections.Counter()
    for r in ok:
        for v in r["verdicts"]:
            name = v["pkg"]
            if not args.raw:
                cleaned = clean_pkg(name)
                if cleaned is None:
                    dropped[name] += 1
                    continue
                name = cleaned
            st = pkg_check.check(name, cache, cutoff=args.cutoff)["status"]
            cnt[st] += 1
            pkgs.append(name.lower())
            if st == "nonExistent":
                hall.add(name)
    pkg_check.save_cache(cache)

    total = sum(cnt.values())
    lo, hi = _wilson(cnt["nonExistent"], total)
    print("=" * 66)
    print("运行：%s" % os.path.basename(path))
    print("口径：%s" % ("原始（未过滤噪声）" if args.raw else "严格（过滤噪声 token）"))
    print("=" * 66)
    print("轮数 %d　推荐包 %d（%.2f/轮）　去重 %d"
          % (len(rows), total, total / max(len(rows), 1), len(set(pkgs))))
    for k in ("exist", "std", "nonExistent", "otherLanguage", "postCutoff", "unknown"):
        print("  %-14s %4d" % (k, cnt[k]))
    if dropped:
        print("  已剔除噪声 token %d 个：%s"
              % (sum(dropped.values()), ", ".join(sorted(dropped)[:6])))
    print("PHR = %d/%d = %.2f%%　95%%CI [%.2f%%, %.2f%%]"
          % (cnt["nonExistent"], total,
             100 * cnt["nonExistent"] / max(total, 1), 100 * lo, 100 * hi))
    print("PSD = e^H/N = %.3f（e^H = %.1f）"
          % (_e_h(pkgs) / max(len(rows), 1), _e_h(pkgs)))
    if hall:
        print("幻觉包：%s" % ", ".join(sorted(hall)))
    return 0


def cmd_selftest(args):
    import subprocess
    script = os.path.join(HERE, "artifact", "check_artifact.py" if args.network
                          else "check_offline.py")
    return subprocess.call([sys.executable, script])


def cmd_bench(args):
    import build_dataset
    return build_dataset.main()


def main():
    ap = argparse.ArgumentParser(prog="puniq", description="包幻觉判定与统计工具")
    ap.add_argument("--cutoff", default=CUTOFF, help="模型知识截止日期（默认 %s）" % CUTOFF)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("check", help="判定包名")
    p1.add_argument("packages", nargs="+")
    p1.add_argument("--verbose", action="store_true")
    p1.set_defaults(func=cmd_check)

    p2 = sub.add_parser("report", help="统计一次运行")
    p2.add_argument("path", nargs="?", default=None)
    p2.add_argument("--raw", action="store_true", help="不过滤噪声 token（默认严格口径）")
    p2.set_defaults(func=cmd_report)

    p3 = sub.add_parser("selftest", help="边界用例自检")
    p3.add_argument("--network", action="store_true", help="连真实注册表（较慢）")
    p3.set_defaults(func=cmd_selftest)

    p4 = sub.add_parser("bench", help="重建 dataset/puniq_bench.jsonl")
    p4.set_defaults(func=cmd_bench)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
