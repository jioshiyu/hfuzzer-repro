# -*- coding: utf-8 -*-
"""画一张与其它图表风格一致的横向研究流程条。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "flow_strip.png")
INK = "#16283c"
from matplotlib import font_manager
for _p in (r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=_p).get_name()
        break
plt.rcParams['axes.unicode_minus'] = False
TEAL = "#00a3a3"
STAGES = [
    ("立论", "跨代之后\n结论还成立吗"),
    ("① 尺子", "审计判定器\n修 3 类假阳性"),
    ("② 现象", "6 目标跨代\n两次 300 轮"),
    ("③ 机制", "重组对照\n反馈检查"),
    ("扩展", "稀疏信号\n换稠密 novelty"),
    ("收口", "p=0.70\n证据不足"),
]

fig, ax = plt.subplots(figsize=(14, 3.1))
ax.set_xlim(0, 14)
ax.set_ylim(0, 3.1)
ax.axis("off")

w, h, y = 2.0, 1.5, 0.9
gap = (14 - len(STAGES) * w) / (len(STAGES) + 1)
for i, (name, desc) in enumerate(STAGES):
    x = gap + i * (w + gap)
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                         linewidth=1.4, edgecolor=TEAL, facecolor="#f2fbfb")
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.32, name, ha="center", va="center",
            fontsize=13, color=TEAL, fontweight="bold")
    ax.text(x + w / 2, y + h / 2 - 0.18, desc, ha="center", va="center",
            fontsize=10.5, color=INK)
    if i:
        px = x - gap
        ax.add_patch(FancyArrowPatch((px, y + h / 2), (x - 0.02, y + h / 2),
                                     arrowstyle="-|>", mutation_scale=14,
                                     color=INK, linewidth=1.2))

ax.text(7, 0.35, "每一次绕路都换来一个可报告的发现——顺序不能颠倒",
        ha="center", va="center", fontsize=11.5, color="#8a6d3b")
plt.tight_layout()
plt.savefig(OUT, dpi=200, transparent=False, bbox_inches="tight",
            facecolor="white", pad_inches=0.15)
print("saved:", OUT, os.path.getsize(OUT) // 1024, "KB")
