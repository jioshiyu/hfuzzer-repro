# -*- coding: utf-8 -*-
"""I3：为什么稠密奖励比稀疏奖励更有效——模拟验证（纯离线，零 API 成本）。

论点（修正版）
--------------
"新颖度奖励方差更小"是**错的**：Bernoulli 的方差 p(1-p) 在 p=0.3 时更大。

正确的论证是**信号可用频率**：
  · 论文的 HS 只在"发现新幻觉"时为 1，实测频率 ≈ 1/1803 ≈ 0.05%
  · PSN 的新颖度在"产生新包"时为 1，实测频率 ≈ 30%
在同样的轮数 T 内，可用于更新权重的**有效反馈次数**相差约 1/p 倍。
对 UCB / 加权抽样这类算法，regret 上界 ∝ √(K·T_eff·log T_eff)，
因此有效样本减少 1/p 会让 regret 放大约 1/√p 倍。

本脚本用两个平行的 bandit 模拟验证这个量级：
  臂数 K=50，每条臂的真实价值 v_i ~ U(0,1)（"产生新包的概率"）
  每轮选一条臂、观测一次 reward
  稀疏场景：只有 p_obs 比例的轮次能观测到 reward（模拟 HS 的可用率）
  比较两种 p_obs 下的累计 regret。
"""

import math
import os
import random
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))


def run(K=50, T=20000, p_obs=1.0, seed=0, c=0.5):
    """返回累计 regret。reward 只在以概率 p_obs 的轮次可见（模拟稀疏信号）。"""
    rng = random.Random(seed)
    true_v = [rng.random() for _ in range(K)]
    best = max(true_v)
    n = [0] * K
    q = [0.0] * K          # 估计值
    regret = 0.0
    for t in range(1, T + 1):
        # UCB1
        ucb = [(q[i] + c * math.sqrt(math.log(t) / n[i])) if n[i] else float("inf")
               for i in range(K)]
        i = int(np.argmax(ucb))
        regret += best - true_v[i]
        n[i] += 1
        if rng.random() < p_obs:                     # 只有部分轮次能拿到信号
            r = 1.0 if rng.random() < true_v[i] else 0.0
            q[i] += (r - q[i]) / n[i]
    return regret


def main():
    K, T = 50, 20000
    settings = [
        ("HS 式稀疏信号 p=0.0005", 0.0005),
        ("PSN 式稠密信号 p=0.30", 0.30),
        ("理想（每轮都有信号）", 1.0),
    ]
    print("=" * 74)
    print("I3 模拟：信号可用频率对探索效率的影响（K=%d 臂，T=%d 轮，3 次重复）" % (K, T))
    print("=" * 74)
    print("%-26s %12s %12s" % ("场景", "平均 regret", "相对理想"))
    base = None
    rows = []
    for name, p in settings:
        rs = [run(K=K, T=T, p_obs=p, seed=s) for s in range(3)]
        m = sum(rs) / len(rs)
        rows.append((name, p, m))
        if p == 1.0:
            base = m
    for name, p, m in rows:
        print("%-26s %12.1f %11.1fx" % (name, m, m / max(base, 1e-9)))
    print()
    print("理论预期：有效样本 ∝ p，regret ∝ 1/√p；")
    for name, p, m in rows:
        if p < 1.0:
            print("  p=%-8g 理论放大 1/√p = %.1fx" % (p, 1 / math.sqrt(p)))

    out = os.path.join(HERE, "reports", "I3_simulation.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# I3 模拟：稀疏 vs 稠密奖励\n\n")
        f.write("| 场景 | p_obs | 平均 regret | 相对理想 |\n|---|---|---|---|\n")
        for name, p, m in rows:
            f.write("| %s | %.4g | %.1f | %.1fx |\n" % (name, p, m, m / max(base, 1e-9)))
        f.write("\n理论：有效样本 ∝ p，regret ∝ 1/√p。\n")
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
