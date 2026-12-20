# -*- coding: utf-8 -*-
"""工件自检：包判定边界用例集（可复用的回归测试）。

为什么有这个文件
----------------
我们在复现 HFuzzer 的过程中踩到两类**会系统性虚报幻觉**的坑，任何后续做同类测量的人都会踩：

  坑 1（标准库子模块）：`concurrent.futures` / `urllib.parse` / `http.server`
        不在 `sys.stdlib_module_names` 里（那里只有顶层名），会被判成"不存在的包"。
        我们未修复时 PHR = 0.74%，恰好落进论文 GPT-4o 的 0.26–0.66% 区间，
        **极易被误认为"复现成功"**。

  坑 2（安装命令写成句子）：模型偶尔输出 `pip install commands to output.`，
        朴素的分词会抽出 `commands` / `to` / `output.` 当成包名。

本文件把这两类边界固化成用例，任何人改动了判定逻辑都可以一条命令回归：

    python artifact/check_artifact.py

退出码 0 = 全部通过。
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import pkg_check                                   # noqa: E402
from recount_v3 import clean_pkg                   # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main():
    cases = json.load(open(os.path.join(HERE, "boundary_cases.json"), encoding="utf-8"))
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    print("=" * 86)
    print("工件自检：包判定边界用例（pkg_check 判定 + 噪声过滤）")
    print("=" * 86)

    passed = failed = 0
    print("%-22s %-14s %-14s %-6s %s" % ("输入", "期望", "实际", "结果", "说明"))
    for c in cases["cases"]:
        got = pkg_check.check(c["input"], cache, cutoff="2024-12-01")["status"]
        ok = got == c["expect"]
        passed += ok
        failed += (not ok)
        print("%-22s %-14s %-14s %-6s %s"
              % (c["input"], c["expect"], got, "PASS" if ok else "FAIL", c["why"][:40]))

    print("\n" + "-" * 86)
    print("噪声过滤（clean_pkg 应把它们全部判为非包名）")
    npass = nfail = 0
    for c in cases["noise_cases"]:
        kept = clean_pkg(c["input"])
        ok = kept is None
        npass += ok
        nfail += (not ok)
        print("%-18s 结果=%-12s %-6s %s"
              % (c["input"], "已过滤" if ok else "误留→%s" % kept,
                 "PASS" if ok else "FAIL", c["why"][:40]))

    pkg_check.save_cache(cache)
    total, ok_total = passed + npass, passed + npass
    print("\n" + "=" * 86)
    print("判定用例：%d/%d 通过　噪声用例：%d/%d 通过　**总通过率 %.1f%%**"
          % (passed, passed + failed, npass, npass + nfail,
             100 * (passed + npass) / max(passed + failed + npass + nfail, 1)))
    print("=" * 86)
    return 0 if (failed + nfail) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
