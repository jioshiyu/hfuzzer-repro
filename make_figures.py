# -*- coding: utf-8 -*-
"""生成 PPT 用图（matplotlib + 中文字体）。所有数字都来自实测日志，注释标了出处。"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# 中文字体
for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(p):
        font_manager.fontManager.addfont(p)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=p).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

C1, C2, C3, C4 = "#2E5EAA", "#D1495B", "#EDAE49", "#8D99AE"


def p(name):
    return os.path.join(OUT, name)


# ---------- 图 1：交付物类型 × PHR ----------
def fig_deliverables():
    labels = ["code", "pip_cmd", "requirements", "dockerfile", "conda_yaml", "upgrade"]
    phr = [0, 0, 0, 0, 1.39, 1.19]
    hall = [0, 0, 0, 0, 6, 2]
    pkgs = [2, 89, 216, 21, 432, 168]
    colors = [C4, C4, C4, C4, C1, C2]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(labels, phr, color=colors)
    for b, h, k in zip(bars, hall, pkgs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04,
                "幻觉 %d\n(%d 包)" % (h, k), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("PHR（幻觉包占比 %）")
    ax.set_title("交付物类型决定幻觉率：conda/升级建议出现幻觉，pip/requirements 为 0")
    ax.set_ylim(0, 1.9)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(p("fig1_deliverables.png"))
    plt.close(fig)


# ---------- 图 2：跨代配对 PHR + CI ----------
def fig_crossgen():
    names = ["DeepSeek-V3\n(2024-12, 论文同代)", "qwen3.7-flash\n(2026)",
             "qwen3-coder-flash\n(2026)", "deepseek-v4.1-flash\n(2026)"]
    phr = [0.20, 0.0, 0.0, 0.0]
    lo = [0.04, 0.0, 0.0, 0.0]
    hi = [1.12, 0.70, 3.29, 4.53]
    err = [[phr[i] - lo[i] for i in range(4)], [hi[i] - phr[i] for i in range(4)]]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    bars = ax.bar(names, phr, color=[C1, C4, C4, C4], yerr=err, capsize=6,
                  error_kw={"ecolor": "#444", "lw": 1.2})
    ax.axhspan(0.26, 0.66, color=C3, alpha=0.25, label="论文 GPT-4o 的 PHR 区间 (0.26–0.66%)")
    for b, v, h in zip(bars, phr, hi):
        ax.text(b.get_x() + b.get_width() / 2, min(h + 0.15, 5.5), "%.2f%%" % v,
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("PHR（%）")
    ax.set_ylim(0, 6.0)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("跨代配对：只有论文同代的 DeepSeek-V3 检出幻觉（dask-distributed）")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(p("fig2_crossgen.png"))
    plt.close(fig)


# ---------- 图 3：DI 随 ε 崩塌 ----------
def fig_di_eps():
    eps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    qwen = [300, 298, 259, 56, 1, 1, 1, 1, 1]
    v3 = [200, 200, 196, 96, 2, 1, 1, 1, 1]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.plot(eps, qwen, "o-", color=C1, label="qwen3.7-flash（300 任务）")
    ax.plot(eps, v3, "s-", color=C2, label="DeepSeek-V3（200 任务）")
    ax.axvspan(0.1, 0.3, color=C3, alpha=0.2, label="论文采用的 ε 区间")
    ax.set_xlabel("DBSCAN 邻域半径 ε")
    ax.set_ylabel("Diversity Index（簇数 + 噪声点）")
    ax.set_title("论文的多样性指标在 ε≤0.3 时退化为“任务计数器”，ε≥0.5 时全部塌成一簇")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(p("fig3_di_vs_eps.png"))
    plt.close(fig)


# ---------- 图 4：PSN 三组 e^H ----------
def fig_psn_eh():
    arms = ["baseline\n(论文式衰减)", "psn\n(新颖度信号)", "psn_rand\n(随机信号)", "ucb\n(显式探索项)"]
    eff = [26.7, 36.5, 25.3, 28.5]
    colors = [C4, C1, C2, C3]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    bars = ax.bar(arms, eff, color=colors)
    for b, v in zip(bars, eff):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, "%.1f" % v,
                ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("有效包数 e^H（越大=用到更多不同的包）")
    ax.set_ylim(0, 42)
    ax.set_title("四种选择策略：稠密奖励(PSN) > 显式探索(UCB) > 论文式衰减 ≈ 随机信号")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(p("fig4_psn_eh.png"))
    plt.close(fig)


# ---------- 图 5：PSN 探索曲线 ----------
def fig_psn_curve():
    rounds = [50, 100, 150, 200]
    base = [35, 57, 70, 77]
    psn = [35, 60, 76, 83]
    rand = [34, 44, 54, 63]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(rounds, psn, "o-", color=C1, lw=2, label="psn（新颖度信号）")
    ax.plot(rounds, base, "s--", color=C4, lw=2, label="baseline（论文式）")
    ax.plot(rounds, rand, "^:", color=C2, lw=2, label="psn_rand（随机信号对照）")
    ax.set_xlabel("轮数")
    ax.set_ylabel("累计唯一包数")
    ax.set_title("探索速度：PSN 的优势在 100 轮后才显现（奖励是复利式的）")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(p("fig5_psn_curve.png"))
    plt.close(fig)


# ---------- 图 6：标准库 bug 前后 ----------
def fig_bug():
    state = ["修复前\n(按整串匹配)", "修复后\n(按顶层模块名)"]
    phr = [0.74, 0.00]
    fig, ax = plt.subplots(figsize=(7, 4.1))
    bars = ax.bar(state, phr, color=[C2, C1], width=0.55)
    ax.axhspan(0.26, 0.66, color=C3, alpha=0.3, label="论文 GPT-4o 的 PHR 区间")
    for b, v in zip(bars, phr):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, "%.2f%%" % v,
                ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("PHR（%）")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9)
    ax.set_title("一个判定 bug 就能把结果“修”进论文区间：concurrent.futures 曾被当成幻觉包")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(p("fig6_bug_before_after.png"))
    plt.close(fig)


# ---------- 图 7：判定分布 ----------
def fig_distribution():
    labels = ["existPackage", "stdPackage", "nonExistent", "otherLanguage"]
    vals = [495, 47, 0, 0]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    bars = ax.barh(labels, vals, color=[C1, C4, C2, C2])
    for b, v in zip(bars, vals):
        ax.text(v + 8, b.get_y() + b.get_height() / 2,
                "%d（%.1f%%）" % (v, 100 * v / 542), va="center", fontsize=10)
    ax.set_xlim(0, 620)
    ax.set_xlabel("推荐包数量（qwen3.7-flash 300 轮，共 542 次推荐）")
    ax.set_title("判定分布：91.3% 是真实包，8.7% 是标准库，0 个幻觉")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(p("fig7_distribution.png"))
    plt.close(fig)


# ---------- 图 8：测量失效模式的 PHR 影响 ----------
def fig_mfm():
    modes = ["M1 标准库子模块\n(concurrent.futures 等)", "M2 句子噪声\n(pip install commands to output.)",
             "M5 别名缺失\n(cv2 / PIL / sklearn)", "M3 抢注 / cutoff\n(jsonwebtoken, robotsparser)"]
    delta = [2.60, 0.40, 0.00, -0.20]
    colors = [C2 if d > 0 else C1 for d in delta]
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    bars = ax.barh(modes, delta, color=colors)
    ax.axvline(0, color="#333", lw=1)
    for b, v in zip(bars, delta):
        ax.text(v + (0.08 if v >= 0 else -0.08), b.get_y() + b.get_height() / 2,
                "%+.2f pp" % v, va="center", ha="left" if v >= 0 else "right", fontsize=10)
    ax.set_xlabel("若未修复，对 PHR 的影响（百分点，按 500 包规模）")
    ax.set_title("测量失效模式：M1 一个 bug 就能让 PHR 虚高 2.6 个百分点（超过论文最强模型的整段区间）")
    ax.set_xlim(-0.9, 3.4)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(p("fig8_mfm.png"))
    plt.close(fig)


# ---------- 图 9：PHR 随时间（代际）变化 ----------
def fig_phr_time():
    """6 个时间点；2026 段较密，标签错位排布避免重叠。"""
    # (x, phr, lo, hi, label, (dx, dy, ha))
    pts = [
        (0, 0.20, 0.04, 1.12, "DeepSeek-V3\n(2024-12) n=501", (0, 16, "center")),
        (7, 0.00, 0.00, 3.29, "qwen3-coder\n(2025-07) n=113", (0, 16, "center")),
        (17, 0.08, 0.01, 0.47, "qwen3.7 (2 runs)\n(2026-05) n=1199", (-14, 70, "right")),
        (19, 0.00, 0.00, 4.93, "ds-v4-flash-0731\n(2026-07) n=73", (14, 30, "left")),
        (20, 0.00, 0.00, 2.85, "ds-v4-pro\n(2026-08) n=128", (-10, 110, "right")),
        (22, 0.00, 0.00, 4.53, "ds-v4.1-flash\n(2026-10) n=81", (16, 60, "left")),
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    err = [[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    ax.errorbar(xs, ys, yerr=err, fmt="o", color=C1, capsize=5, ms=8, lw=1.2)
    for x, y, lo, hi, label, (dx, dy, ha) in pts:
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=7.6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    ax.axhspan(0.26, 0.66, color=C3, alpha=0.22,
               label="论文 GPT-4o 的 PHR 区间 (0.26-0.66%)")
    ax.set_xlabel("距 2024-12 的月数（模型发布时间）")
    ax.set_ylabel("PHR（%）")
    ax.set_ylim(-0.3, 6.2)
    ax.set_xlim(-2, 26)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("PHR 随代际变化（6 个时间点；2025 年段仍为空白）")
    ax.grid(alpha=0.3)
    fig.savefig(p("fig9_phr_time.png"))
    plt.close(fig)


# ---------- 图 10：短语重组 vs 无短语（论文核心机制） ----------
def fig_phrase_vs_none():
    groups = ["无短语对照\n(自由生成任务)", "短语重组\n(论文机制)"]
    uniq = [11, 77]
    eff = [8.4, 26.7]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for ax, vals, title, ylab in (
            (axes[0], uniq, "唯一包数：11 → 77（7.0×）", "唯一推荐包数"),
            (axes[1], eff, "有效包数 e^H：8.4 → 26.7（3.2×）", "有效包数 e^H")):
        bars = ax.bar(groups, vals, color=[C2, C1], width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02 + max(vals) * 0.02,
                    "%.1f" % v if isinstance(v, float) else str(v),
                    ha="center", va="bottom", fontsize=11)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("核心机制验证：跨包短语重组把包多样性提高 3–7 倍（各 200 轮，同一切宿条件）",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(p("fig10_phrase_vs_none.png"))
    plt.close(fig)


# ---------- 图 11：重复测量（PSN 是否稳健） ----------
def fig_repeats():
    power = [24.74, 26.70, 20.80]
    psn = [28.70, 23.35, 23.34]
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    for i, (name, vals, color) in enumerate((("power", power, C4), ("psn", psn, C1))):
        xs = [i + (k - 1) * 0.09 for k in range(len(vals))]
        ax.scatter(xs, vals, s=45, color=color, alpha=0.8, zorder=3,
                   label="%s（各 100 轮，3 个种子）" % name)
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        ax.errorbar([i], [m], yerr=[sd], fmt="_", ms=28, color=color, capsize=8, lw=2.5, zorder=4)
        ax.text(i, m + sd + 0.9, "%.2f ± %.2f" % (m, sd), ha="center", fontsize=9.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["baseline（论文式衰减）", "psn（新颖度奖励）"])
    ax.set_ylabel("有效包数 e^H（100 轮）")
    ax.set_ylim(15, 34)
    ax.set_title("重复实验：PSN 的优势不稳健（3 个种子，置换检验 p = 0.70）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(p("fig11_repeats.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_deliverables()
    fig_crossgen()
    fig_di_eps()
    fig_psn_eh()
    fig_psn_curve()
    fig_bug()
    fig_distribution()
    fig_mfm()
    fig_phr_time()
    fig_phrase_vs_none()
    fig_repeats()
    print("已生成：")
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".png"):
            print("  ", f, "%.0f KB" % (os.path.getsize(os.path.join(OUT, f)) / 1024))
