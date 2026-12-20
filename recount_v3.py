# -*- coding: utf-8 -*-
"""对 V3 那 200 轮做"严格重算"：先过滤解析噪声，再判定。

为什么需要
----------
原始统计报出 3 个 nonExistent：`dask-distributed`、`command:`、`output.`。
后两个明显是**安装命令写成了英文句子**（例如 "pip install commands to output."），
是抽取噪声而非模型编造包名。必须先用严格规则过滤，否则会把格式失败算成幻觉，
复现论文时会得到"虚假的正面结果"——和我们之前在标准库子模块上踩的坑属于同一类风险。
"""

import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkg_check                                       # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))

# 英文虚词/常见词：出现在 pip install 后面基本可断定是"命令写成了句子"
STOP = {
    "to", "and", "or", "the", "a", "an", "with", "for", "from", "in", "on", "of",
    "output", "outputs", "command", "commands", "module", "modules", "package",
    "packages", "library", "libraries", "install", "install.", "using", "via",
    "then", "these", "those", "this", "that", "it", "them", "all", "both",
    # 工具名 / 解释器名：出现在 PACKAGES 行里不是包。
    # 只做**整词**匹配，因此 python-docx / python-dateutil 这类真实包不受影响。
    "python", "python3", "pip", "pip3", "conda", "npm", "git", "sudo", "apt",
    "brew", "docker", "bash", "shell",
}

TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._-]*$")


def clean_pkg(tok):
    """返回规范化包名；判定为噪声则返回 None。"""
    t = (tok or "").strip().strip("\"'`,;")
    t = t.strip()
    if not t:
        return None
    # M2 变体：模型在安装命令里写说明性短语（"No packages needed" / "no-deps required"）
    if re.match(r"^(no|not|none)[-_ ]?(packages?|deps?|dependencies|requirements)", t, re.I):
        return None
    if ":" in t or t.endswith(".") and len(t) <= 12 and t.count("-") == 0:
        return None
    t = t.rstrip(".")
    if not t or not TOKEN_RE.match(t):
        return None
    if t.lower() in STOP:
        return None
    if len(t) < 2:
        return None
    return t


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "runs", "recomb_20261107_204745.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    cache = pkg_check.load_cache()
    pkg_check.health_check(verbose=False)

    raw_tokens, kept, dropped = 0, 0, []
    status = {}
    uniq = {}
    drops = {}
    for r in rows:
        for tok in (r.get("packages") or []):
            raw_tokens += 1
            p = clean_pkg(tok)
            if p is None:
                drops[tok] = drops.get(tok, 0) + 1
                continue
            kept += 1
            e = pkg_check.check(p, cache, cutoff="2024-12-01")
            status[e["status"]] = status.get(e["status"], 0) + 1
            uniq[p.lower()] = e["status"]
    pkg_check.save_cache(cache)

    n = len(rows)
    lo, hi = wilson(status.get("nonExistent", 0), kept)
    print("=" * 62)
    print("V3 200 轮 · 严格重算")
    print("=" * 62)
    print("轮数 %d，原始包 token %d，过滤后 %d，剔除噪声 %d"
          % (n, raw_tokens, kept, sum(drops.values())))
    print("\n被剔除的噪声 token（前 12）：")
    for t, c in sorted(drops.items(), key=lambda x: -x[1])[:12]:
        print("  %-18r × %d" % (t, c))
    print("\n判定分布：")
    for k in ("exist", "std", "nonExistent", "otherLanguage", "postCutoff", "unknown"):
        print("  %-14s %4d" % (k, status.get(k, 0)))
    hallu = sorted(k for k, s in uniq.items() if s == "nonExistent")
    print("\n唯一幻觉包 %d：%s" % (len(hallu), ", ".join(hallu) or "-"))
    print("PHR = %d/%d = %.2f%%　95%%CI [%.2f%%, %.2f%%]"
          % (status.get("nonExistent", 0), kept,
             100 * status.get("nonExistent", 0) / max(kept, 1), 100 * lo, 100 * hi))
    print("（论文 DeepSeek-V3 档：0.26–0.66%%）")

    out = os.path.join(HERE, "reports", "recount_v3_200.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# V3 200 轮 · 严格重算\n\n")
        f.write("- 原始 token：%d，过滤后：%d，剔除噪声：%d\n"
                % (raw_tokens, kept, sum(drops.values())))
        f.write("\n| 判定 | 数量 |\n|---|---|\n")
        for k in ("exist", "std", "nonExistent", "otherLanguage", "postCutoff", "unknown"):
            f.write("| `%s` | %d |\n" % (k, status.get(k, 0)))
        f.write("\n- **PHR = %.2f%%**，95%%CI [%.2f%%, %.2f%%]\n"
                % (100 * status.get("nonExistent", 0) / max(kept, 1), 100 * lo, 100 * hi))
        f.write("- 唯一幻觉包：%s\n\n" % (", ".join(hallu) or "无"))
        f.write("## 被剔除的噪声 token\n\n| token | 次数 |\n|---|---|\n")
        for t, c in sorted(drops.items(), key=lambda x: -x[1]):
            f.write("| `%s` | %d |\n" % (t, c))
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
