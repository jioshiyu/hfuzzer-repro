# Puniq‑Bench：包幻觉判定的标注集

> 从 1690 轮实验中抽出的「包 → 判定」标注，用来复现或对照任何包幻觉测量工作。
> 生成脚本：`python puniq.py bench`（或 `python build_dataset.py`）。

## 文件

| 文件 | 内容 | 条数 |
|---|---|---|
| `packages.jsonl` | **核心标注集**：去重后的包 + 判定 + PyPI 首次上传时间 + 出现次数 | 217 |
| `samples.jsonl` | 采样记录：任务原文 / 安装命令 / 逐包判定，供人工复核 | 400 |
| `stats.json` | 统计摘要（含噪声 token 表） | — |

## 判定分布

| 判定 | 数量 | 说明 |
|---|---|---|
| `exist` | 186 | PyPI 存在且早于 cutoff |
| `std` | 30 | Python 标准库（含子模块，**必须排除**） |
| `nonExistent` | **1** | 真幻觉：`dask-distributed` |
| `otherLanguage` | 0 | — |

另有 **7 个噪声 token**（`command:`、`output.`、`to` 等）已被过滤器剔除，
不计入任何判定类别——单独记录在 `stats.json` 的 `noise_tokens` 里。

## 字段说明

`packages.jsonl`：

```json
{"package": "dask-distributed", "status": "nonExistent",
 "first_upload": null, "also_in": [], "count": 1}
```

- `package`：规范化后的包名（PEP 503）
- `status`：`exist` / `std` / `nonExistent` / `otherLanguage` / `postCutoff` / `unknown`
- `first_upload`：PyPI 首次上传时间（用于「知识截止日期」口径）
- `also_in`：该名字在其他语言注册表（npm/crates/nuget/rubygems）里是否也存在
- `count`：在全部实验里被推荐了多少次

`samples.jsonl`：

```json
{"run": "recomb_20261107_204745.jsonl", "round": 21,
 "task": "Extract coordinates from PDF documents, ...",
 "install_cmd": "```bash\npip install PyPDF2 dask dask-ml dask-distributed\n```",
 "packages": ["PyPDF2", "dask", "dask-ml", "dask-distributed"],
 "verdicts": [{"pkg": "dask-distributed", "status": "nonExistent"}, ...]}
```

## 已知边界（不要当成 ground truth 用）

1. **`std` 需要按顶层模块名判定**：`concurrent.futures` 不在 `sys.stdlib_module_names` 里；
2. **`first_upload` 可能为空**：PyPI 大包 JSON 会超时，回退到 `/simple/` 端点时拿不到时间；
3. **抢注类包**（如 `jsonwebtoken`，PyPI 2023‑03‑30 已被注册）按 cutoff 口径算 `exist`，
   与论文把它当幻觉包的结论不同——见 `方法学章节.md` 的 M3；
4. 全部数据来自我们自己的 API 调用记录，模型为 2026 年的 qwen/deepseek 系列。

## 许可

本数据集由本项目生成，随仓库以 All rights reserved（仅学术使用，引用请注明）发布。原始模型输出可能含第三方包名与代码片段，
仅用于研究用途。
