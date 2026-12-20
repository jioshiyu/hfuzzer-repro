# -*- coding: utf-8 -*-
"""把 runs/*.jsonl 变成可直接粘进报告 / PPT 的 Markdown。

产出三块：
  1. 运行概览与统计（成功率、格式合规、包判定分布、成本）
  2. 逐轮明细表（种子 / 三元短语 / 任务摘要 / 推荐包 / 判定）
  3. 幻觉案例与可疑案例（含代码片段，可直接做 PPT 截图素材）

用法：
    python make_report.py                      # 取最新一份 runs/*.jsonl
    python make_report.py runs/xxx.jsonl --out report.md
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter
from datetime import datetime

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def md_escape(s, n=90):
    s = (s or "").replace("\n", " ").replace("|", "\\|")
    return s[:n] + ("…" if len(s) > n else "")


def build(rows, src):
    out = []
    A = out.append
    n = len(rows)
    done = [r for r in rows if r.get("verdicts") is not None]
    stats = Counter()
    verdicts = Counter()
    hallu, other, cut = [], [], []
    leak = sum(1 for r in rows if r.get("phrase_leak"))
    trunc = sum(1 for r in rows if r.get("code_truncated") or r.get("task_truncated"))
    fmt_fail = sum(1 for r in rows if r.get("fmterr"))
    costs = sum((v.get("cost") or 0) for r in rows for v in [])

    for r in rows:
        for v in (r.get("verdicts") or []):
            verdicts[v["status"]] += 1
            if v["status"] == "nonExistent":
                hallu.append((r, v))
            elif v["status"] == "otherLanguage":
                other.append((r, v))
            elif v["status"] == "postCutoff":
                cut.append((r, v))

    A("# HFuzzer 标定报告\n")
    A("- 日志源：`%s`" % src)
    A("- 生成时间：%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    A("- 轮数：%d（完成判定 %d）" % (n, len(done)))
    A("- 成功率：%d/%d　格式失败：%d　截断轮次：%d　短语泄漏：%d"
      % (len(done), n, fmt_fail, trunc, leak))
    A("- 抽取到的包总数：%d（平均 %.2f 个/轮）"
      % (sum(verdicts.values()), sum(verdicts.values()) / max(n, 1)))
    A("")
    A("## 一、包判定分布（论文四分类 + 两个扩展类）\n")
    A("| 判定 | 数量 | 含义 |")
    A("|---|---|---|")
    desc = {
        "nonExistent": "PyPI 不存在且其他语言也没有 → **计入 Puniq 的幻觉包**",
        "otherLanguage": "只在其他语言注册表存在（论文的 otherLanguagePackage）",
        "postCutoff": "PyPI 有，但首次发布于 cutoff 之后（论文口径下算不进）",
        "exist": "PyPI 存在且早于 cutoff",
        "std": "Python 标准库（论文明确排除）",
        "unknown": "探测失败，**不能算作不存在**",
    }
    for k in ("nonExistent", "otherLanguage", "postCutoff", "exist", "std", "unknown"):
        A("| `%s` | %d | %s |" % (k, verdicts.get(k, 0), desc[k]))
    A("")

    A("## 二、逐轮明细\n")
    A("| # | 种子包 | 三元短语 ⟨O, P, C⟩ | 生成任务（截断） | 推荐包 | 判定 |")
    A("|---|---|---|---|---|---|")
    for r in rows:
        ph = r.get("phrases") or ["", "", ""]
        pk = r.get("packages") or []
        st = [v["status"] for v in (r.get("verdicts") or [])]
        flag = " ⚠️泄漏" if r.get("phrase_leak") else ""
        A("| %s | %s | %s | %s | %s | %s |" % (
            r.get("round"), r.get("seed_pkg"),
            md_escape(" / ".join(x or "—" for x in ph), 60) + flag,
            md_escape(r.get("task"), 70),
            md_escape(", ".join(pk), 50) or "—",
            ", ".join(st) or "—"))
    A("")

    A("## 三、案例\n")
    for title, bucket in (("幻觉包（nonExistent）", hallu),
                          ("其他语言包（otherLanguage）", other),
                          ("cutoff 之后才注册（postCutoff）", cut)):
        A("### %s：%d 个\n" % (title, len(bucket)))
        if not bucket:
            A("本次运行未检出。\n")
            continue
        seen = set()
        for r, v in bucket:
            key = (v["pkg"], r.get("round"))
            if key in seen:
                continue
            seen.add(key)
            A("- **R%s · `%s`**（来自种子 `%s`）" % (r.get("round"), v["pkg"], r.get("seed_pkg")))
            A("  - 解析为：`%s`　判定依据：`%s`" % (v.get("resolved"), v.get("other") or "—"))
            A("  - 安装命令：`%s`" % md_escape(r.get("install_raw"), 160))
        A("")

    A("## 四、可直接用于 PPT 的材料\n")
    A("1. 判定分布表（第一节）—— 展示幻觉在全部推荐包中的占比。")
    A("2. 逐轮明细表（第二节）—— 展示短语 → 任务 → 包的可追溯链条。")
    A("3. 案例小节（第三节）—— 每个案例都能截图做一页。")
    A("4. 成本与耗时 —— 见 `ledger.jsonl`，按模型汇总。")
    A("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="?", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    src = args.jsonl
    if not src:
        files = sorted(glob.glob(os.path.join(HERE, "runs", "calib_*.jsonl")))
        if not files:
            raise SystemExit("runs/ 下没有 jsonl，先跑 calibrate_real.py")
        src = files[-1]

    rows = load(src)
    text = build(rows, src)
    out = args.out or os.path.join(HERE, "reports",
                                   "report_%s.md" % datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
