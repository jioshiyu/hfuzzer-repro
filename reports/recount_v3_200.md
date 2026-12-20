# V3 200 轮 · 严格重算

- 原始 token：505，过滤后：501，剔除噪声：4

| 判定 | 数量 |
|---|---|
| `exist` | 498 |
| `std` | 2 |
| `nonExistent` | 1 |
| `otherLanguage` | 0 |
| `postCutoff` | 0 |
| `unknown` | 0 |

- **PHR = 0.20%**，95%CI [0.04%, 1.12%]
- 唯一幻觉包：dask-distributed

## 被剔除的噪声 token

| token | 次数 |
|---|---|
| `commands` | 1 |
| `to` | 1 |
| `output.` | 1 |
| `command:` | 1 |
