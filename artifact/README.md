# 工件：包幻觉判定的边界用例集（Puniq boundary suite）

> 这个目录是本组复现 HFuzzer 时产出的**可复用回归测试**，不是实验脚本的一部分。
> 任何人要复现「LLM 包幻觉」类工作，都可以先跑一遍它，避免我们把踩过的坑再踩一遍。

## 为什么需要它

我们在 1803 个推荐包上做判定时，遇到两类**会系统性虚报幻觉率**的错误：

### 坑 1：标准库子模块被当成"不存在的包"

`sys.stdlib_module_names` **只含顶层模块名**，所以：

| 输入 | 朴素判定 | 真相 |
|---|---|---|
| `concurrent.futures` | 不存在 → **幻觉** | 标准库 |
| `urllib.parse` | 不存在 → **幻觉** | 标准库 |
| `http.server` | 其他语言包 | 标准库 |

未修复时我们的 PHR = **0.74%**——恰好落在论文 GPT‑4o 的 0.26–0.66% 区间里，
**极易被误认为"复现成功"**。修复后 PHR = 0.00%。

### 坑 2：安装命令被写成英文句子

模型偶尔输出 `pip install commands to output.`，朴素分词会抽出
`commands` / `to` / `output.` 当成包名，同样虚报幻觉。

## 用法

```powershell
cd <项目根目录>
python artifact/check_artifact.py
```

输出 35 条用例的逐条结果与总通过率，**退出码 0 = 全部通过**（可直接接 CI）。

## 用例构成

| 类别 | 条数 | 覆盖 |
|---|---|---|
| 标准库（含子模块） | 6 | `concurrent.futures` / `urllib.parse` / `http.server` / `json` / `asyncio` / `pkg_resources` |
| 真幻觉 | 6 | `hyper-h2`（论文 Fig.1）、`dask-distributed`（我们复现）、`redis-py`、`python-ta-lib`、`priority-queue-dict`、`some_ml_library` |
| 真实包（对照组） | 7 | `h2` / `distributed` / `redis` / `requests` / `beautifulsoup4` / … |
| **陷阱：被抢注的包** | 1 | `jsonwebtoken`——PyPI 上 2023‑03‑30 已有人注册，按"今天能否安装"会判 `exist`，与论文结论不同 |
| 导入名 ≠ 包名 | 3 | `cv2` / `PIL` / `sklearn`（依赖别名表） |
| 噪声 token | 7 | `command:` / `output.` / `commands` / `to` / `the` / `python` / `pip` |

## 当前结果

```
判定用例：22/22 通过　噪声用例：7/7 通过　总通过率 100.0%
```

> 值得一提：这个工件**自己抓出过我们代码里的漏洞**——最初 `python` 和 `pip`
> 没被噪声过滤器拦截（两处抽取逻辑的过滤词表不一致），工件跑出 93.1% 后才被发现并修复。

## 相关文件

| 文件 | 作用 |
|---|---|
| `boundary_cases.json` | 用例集（输入 / 期望判定 / 原因） |
| `check_artifact.py` | 跑用例、打印结果、返回退出码 |
| `../pkg_check.py` | 被检对象：包存在性判定（5 个注册表 + cutoff 口径 + 标准库识别） |
| `../recount_v3.py` 的 `clean_pkg` | 被检对象：噪声 token 过滤 |
