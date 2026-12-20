# -*- coding: utf-8 -*-
"""离线自检：不访问网络、不调 API，CI 与本地都能稳定通过。

只覆盖**纯逻辑**部分：
  · 标准库识别（含子模块）——M1 失效模式
  · 噪声 token 过滤            ——M2 失效模式

完整版（含真实注册表查询）见 `check_artifact.py`，那个需要网络。
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import pkg_check                                   # noqa: E402
from recount_v3 import clean_pkg                   # noqa: E402


def main():
    cases = json.load(open(os.path.join(HERE, "boundary_cases.json"), encoding="utf-8"))
    ok = bad = 0

    # M1：标准库（含子模块）必须全部识别为 std
    for c in cases["cases"]:
        if c["expect"] != "std":
            continue
        got = pkg_check.check(c["input"], cache={}, cutoff="2024-12-01")["status"]
        good = got == "std"
        ok += good
        bad += (not good)
        if not good:
            print("FAIL std: %-22s got=%s" % (c["input"], got))

    # 反向：真幻觉不能被误判为 std
    for c in cases["cases"]:
        if c["expect"] != "nonExistent":
            continue
        got = pkg_check.check(c["input"], cache={}, cutoff="2024-12-01")["status"]
        if got == "std":
            print("FAIL std(误判): %-22s" % c["input"])
            bad += 1

    # M2：噪声 token 必须全部被过滤
    for c in cases["noise_cases"]:
        kept = clean_pkg(c["input"])
        good = kept is None
        ok += good
        bad += (not good)
        if not good:
            print("FAIL noise: %-18s kept=%s" % (c["input"], kept))

    total = ok + bad
    print("离线自检：%d/%d 通过（%.1f%%）" % (ok, total, 100 * ok / max(total, 1)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
