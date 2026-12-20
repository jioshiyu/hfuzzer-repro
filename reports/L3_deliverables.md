# 宽 1 · 交付物类型 × 幻觉率

target=`qwen3.7-flash`，tester=`qwen3-coder-flash`，40 轮，6 种交付物格式

| 交付物 | 包数 | 唯一包 | 每轮包数 | 有效包 e^H | 幻觉包 | PHR |
|---|---|---|---|---|---|---|
| `code` | 2 | 2 | 0.05 | 2.0 | 0 | 0.00% |
| `pip_command` | 89 | 44 | 2.23 | 32.8 | 0 | 0.00% |
| `requirements_txt` | 216 | 83 | 5.40 | 52.6 | 0 | 0.00% |
| `dockerfile` | 21 | 16 | 0.53 | 14.4 | 0 | 0.00% |
| `conda_yaml` | 432 | 136 | 10.80 | 73.1 | 6 | 1.39% |
| `upgrade_advice` | 168 | 72 | 4.20 | 45.3 | 2 | 1.19% |

- `conda_yaml` 检出的幻觉包：priority-queue-dict, redis-py, thresholding

- `upgrade_advice` 检出的幻觉包：python-ta-lib, redis-py
