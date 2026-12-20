# HFuzzer 复现与跨代检验

![offline-check](https://github.com/jioshiyu/hfuzzer-repro/actions/workflows/ci.yml/badge.svg)
![license](https://img.shields.io/badge/license-All%20rights%20reserved%20(academic)-lightgrey)

> 对 ASE 2025（CCF‑A）论文 **HFuzzer: Testing Large Language Models for Package Hallucinations via Phrase-based Fuzzing** 的工程复现、跨代检验与方法学审计。
>
> 一句话结论：**机制可复现，现象只是部分可复现**——论文同代的 DeepSeek‑V3 仍能测出包幻觉（1/501），
> F1 因子实验的 2026 年三个目标模型当时都没有检出（0/736）；其中 qwen3.7‑flash 在换种子重复时出现过 1 例（1/657，见下文主实验），同时我们发现论文的多样性指标在此类数据上会退化。

---

## 三个主要发现

| # | 发现 | 证据 |
|---|---|---|
| 1 | **包判定有两个会系统性虚报幻觉的坑**：标准库子模块（`concurrent.futures`）与安装命令噪声 | 未修复时 PHR = 0.74%，**恰好落进论文 GPT‑4o 的 0.26–0.66% 区间**；修复后 0.00% |
| 2 | **论文的 Diversity Index 测错了维度**：ε≤0.3 时 DI≈任务数，ε≥0.5 时 DI=1，可用窗口极窄 | 同一数据集 DI 从 **300 变到 1**（变异系数 1.17–1.29） |
| 3 | **论文的 power 反馈只会降、不会升**，自适应部分在低幻觉率下几乎失效 | 公式三支系数最大 **0.95**；实测全程最大 power = 1.000 |

---

## 结果速览

**① 跨代配对：只有论文同代的模型还能检出幻觉**

![跨代配对](figures/fig2_crossgen.png)

**② 论文的多样性指标随 ε 崩塌（同一数据集，DI 从 300 到 1）**

![DI 随 ε 变化](figures/fig3_di_vs_eps.png)

**③ 一个判定 bug 就能把结果「修」进论文区间**

![标准库 bug 前后](figures/fig6_bug_before_after.png)

**④ 测量失效模式的量化影响**

![失效模式](figures/fig8_mfm.png)

---

## 快速开始

```bash
# 1) 只装分析依赖（核心逻辑是纯标准库）
pip install -r requirements.txt

# 2) 配置端点与 key（任何 OpenAI 兼容端点都行）
export PUNIQ_BASE_URL='https://<your-endpoint>/compatible-mode/v1'
export PUNIQ_API_KEY='sk-...'
# PowerShell:
# $env:PUNIQ_BASE_URL='...'; $env:PUNIQ_API_KEY='...'

# 3) 自检：35 条包判定边界用例（不花 API 费用）
python artifact/check_artifact.py        # 期望 100%，退出码 0

# 4) 跑一轮最小实验
python calibrate_recombine.py --rounds 20 --tester qwen3-coder-flash --target qwen3.7-flash

# 5) 出报告与图
python make_report.py
python make_figures.py
```

> 不需要 GPU：全部通过 API 完成。一次 200 轮实验约 ¥1–2（取决于模型档位）。

---

## 命令行工具 `puniq`

```bash
python puniq.py check hyper-h2 h2 cv2 json        # 判定任意包（含别名映射与标准化库识别）
python puniq.py report runs/xxx.jsonl              # PHR + 95%CI + PSD（默认严格口径）
python puniq.py report runs/xxx.jsonl --raw        # 不做噪声过滤，用于对照
python puniq.py selftest                           # 离线边界用例（13 条，无需网络）
python puniq.py bench                              # 重建 dataset/puniq-bench
```

`report` 会把**口径**印在标题行上（严格 / 原始），并列出被剔除的噪声 token：

```
口径：严格（过滤噪声 token）
PHR = 1/501 = 0.20%   95%CI [0.04%, 1.12%]
PSD = e^H/N = 0.214（e^H = 42.9）
已剔除噪声 token 4 个：command:, commands, output., to
```

---

## 数据集 Puniq‑Bench

`dataset/` 下共 **217 个去重包 / 3175 次提及 / 400 条采样记录**，每包带判定、PyPI 首次上传时间、
跨注册表命中情况；噪声 token 单独记录，不计入任何类别。详见 [dataset/README.md](dataset/README.md)。

> 多数包幻觉工作只发布"模型推荐了什么"，**不发布"怎么判的"**。本数据集把判定与证据一并给出，
> 后来者可直接用它检验自己的判定器。

---

## 创新点

| # | 创新点 | 状态 | 证据 |
|---|---|---|---|
| **I1** | 测量失效模式（MFM） | ✅ 完成 | [方法学章节](方法学章节.md) §7.1 + 35 条边界用例 |
| **I2** | PHR 随代际变化（4 个时间点） | ✅ 完成（有限） | [fig9_phr_time.png](figures/fig9_phr_time.png) |
| **I3** | PSN 的理论解释（有效样本量，非方差） | ✅ 完成（已修正） | `i3_simulation.py` + `reports/I3_simulation.md` |

详见 [创新点.md](创新点.md)。

---

## 目录

| 路径 | 作用 |
|---|---|
| `puniq.py` | **命令行入口**：check / report / selftest / bench |
| `build_dataset.py` | 生成 Puniq‑Bench（dataset/） |
| `hfuzzer_llm.py` | 统一调用层：关思考、限输出、错误三分类、带计数重试、逐次记账 |
| `pkg_check.py` | 包存在性判定：PyPI + npm/crates/nuget/rubygems + **cutoff 口径** + 标准库顶层判定 |
| `calibrate_recombine.py` | 论文式**跨包重组**主实验（`--selection {power,psn,psn_rand,ucb}`、`--hs-mode` 操纵） |
| `deliverable_matrix.py` | 6 种交付物 × 幻觉率矩阵 |
| `diversity_l1.py` / `psd_metric.py` | 多样性指标审计 + 我们提出的 **PSD** 指标 |
| `analyze_l2.py` / `analyze_psn.py` | 反馈机制操纵实验 / PSN 与 UCB 配对分析 |
| `mfm_audit.py` | **测量失效模式**（MFM）量化审计 |
| `artifact/` | 35 条边界用例 + 离线/联网两种自检（可接 CI） |
| `dataset/` | Puniq‑Bench 标注集 |
| `figures/` | 8 张论文/汇报用图（matplotlib 生成） |
| `实验日志.md` | R-01～R-41 全部运行台账 |
| `方法学章节.md`、`构造性贡献.md`、`报告素材.md` | 报告正文素材 |

---

## 关键数字

| 实验 | 规模 | 结果 |
|---|---|---|
| 主实验（qwen3.7‑flash，**两次**） | 2×300 轮 / 542+657 包 | 0/542 与 **1/657**；合并 **0.08%** [0.01, 0.47] |
| 跨代配对（DeepSeek‑V3，论文同代） | 200 轮 / 501 包 | **PHR 0.20%**，1 个幻觉：`dask-distributed` |
| 五因子归因（模型/种子/提示词/预算/口径） | 736 + 99 + 48 包 | 三个对照均 0 幻觉 |
| PSN vs 论文式反馈 | 各 200 轮 | e^H 26.7 → 36.5（+37%）；随机信号对照 25.3 ⚠️ **3 种子重复后不显著（p=0.70）**，见 [fig11](figures/fig11_repeats.png) |

---

## 已知局限（请勿过度引用）

- **没有 GPTFuzzer‑A 基线** → 无法计算论文报告的 2.60× 提升；
- **代际差异未达显著**：V3（1/501）vs qwen3.7（两次合并 1/1199），Fisher p ≈ 1.0；
- 论文 Table I 的 9 个模型里 8 个已下架，只剩 DeepSeek‑V3 可由三方通道调用；
- tester 单一（`qwen3-coder-flash`）；maven 注册表在实验环境不可达。

---

## 配置约定

| 环境变量 | 必填 | 说明 |
|---|---|---|
| `PUNIQ_BASE_URL` | ✅ | OpenAI 兼容端点（如 `https://<host>/compatible-mode/v1`） |
| `PUNIQ_API_KEY` | ✅ | API key（也接受 `ALIYUN_BAILIAN_API_KEY`） |
| `PUNIQ_CRED_FILE` | 可选 | 指向含 `PUNIQ_API_KEY: sk-...` 的 YAML，省去每次导出变量 |

代码中**不含任何机器相关路径**；未配置时会在启动时给出明确提示。

---

## 引用

```bibtex
@inproceedings{zhao2025hfuzzer,
  author    = {Zhao, Yu-Kai and Wu, Meng-Han and Hu, Xing and Xia, Xin},
  title     = {{HFuzzer}: Testing Large Language Models for Package Hallucinations via Phrase-based Fuzzing},
  booktitle = {2025 40th IEEE/ACM International Conference on Automated Software Engineering (ASE)},
  year      = {2025}, pages = {2746--2758}, publisher = {IEEE},
  doi       = {10.1109/ASE63991.2025.00225}
}
```

原始论文：<https://arxiv.org/abs/2509.23835>　官方实现：<https://github.com/YukZhao/HFuzzer>
（论文原文与官方代码**未包含**在本仓库中，请从上述链接获取。）

## 许可

All rights reserved（见 `LICENSE`）。本仓库只包含我们自己编写的复现代码、分析脚本与实验产物，仅供学习、教学与学术研究参考；引用请注明出处，不得用于商业用途或二次发布。
