# -*- coding: utf-8 -*-
"""L1：三种对比口径的多样性指数对比（论文口径 vs 包口径 vs 能力口径）。

要回答的问题
------------
论文用 `text-embedding-3-small` + DBSCAN 在**任务文本**上算 Diversity Index（DI = 簇数 + 噪声点数），
报告 HFuzzer 的任务多样性提升 2.36×。但我们在 740 轮里观察到：
任务读起来各不相同，模型选的包却高度集中（542 次推荐只有 74 个不同包）。
→ **文本多样性可能高估了真实测试覆盖**。

本脚本把"多样性"拆成三个可测口径，一次性给出对比：
    A. 论文口径：任务文本 embedding + DBSCAN → DI = 簇数 + 噪声点
    B. 包口径  ：模型实际推荐包的分布 → 唯一包数、复用率、Shannon 熵、有效包数(e^H)
    C. 覆盖口径：簇层面的"重复包簇"比例 —— 有多少个不同任务簇，主导包是同一个

工程约束
--------
本机没有 sklearn，DBSCAN 用 numpy 自己实现；embedding 走百炼 `qwen3.7-text-embedding-flash`，
结果缓存到 emb_cache.json，重跑不重复请求。

用法：
    python diversity_l1.py                      # 默认分析 qwen-300 与 v3-200 两次运行
    python diversity_l1.py --dry-run            # 只统计包口径，不调 embedding API
"""

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hfuzzer_llm import LLM                              # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "emb_cache.json")
EMB_MODEL = "qwen3.7-text-embedding-flash"


# ---------------- DBSCAN（纯 numpy，余弦距离） ----------------
def l2norm(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def dbscan_cosine(X, eps, min_samples):
    """X 已 L2 归一化；余弦距离 = 1 - dot。返回 labels（-1=噪声，>=0=簇号）。"""
    n = len(X)
    D = 1.0 - X @ X.T
    labels = np.full(n, -1, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cluster = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nb = np.where(D[i] <= eps)[0]
        if len(nb) < min_samples:
            continue                       # 暂时标记为噪声，后面可能被别的核吸收
        labels[i] = cluster
        seeds = collections.deque(nb.tolist())
        while seeds:
            j = seeds.popleft()
            if not visited[j]:
                visited[j] = True
                nb2 = np.where(D[j] <= eps)[0]
                if len(nb2) >= min_samples:
                    seeds.extend(nb2.tolist())
            if labels[j] == -1:
                labels[j] = cluster
        cluster += 1
    return labels


def metrics_for(labels):
    n = len(labels)
    k = int(labels.max()) + 1 if labels.max() >= 0 else 0
    noise = int((labels == -1).sum())
    return {"clusters": k, "noise": noise, "DI": k + noise, "n": n}


# ---------------- embedding（带缓存） ----------------
def load_cache():
    if os.path.exists(CACHE):
        try:
            return json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(c):
    json.dump(c, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)


def embed_texts(texts, log=print):
    cache = load_cache()
    todo = [t for t in texts if hashlib.md5(t.encode()).hexdigest() not in cache]
    log("需要新 embedding 的文本：%d / %d" % (len(todo), len(texts)))
    if todo:
        llm = LLM(model=EMB_MODEL)
        B = 20
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            r = llm.embed(batch)
            if not r.get("ok"):
                log("  embedding 失败：%s" % str(r)[:160])
                continue
            for t, v in zip(batch, r["vectors"]):
                cache[hashlib.md5(t.encode()).hexdigest()] = v
            log("  已嵌入 %d/%d" % (min(i + B, len(todo)), len(todo)))
        save_cache(cache)
    mat = [cache[hashlib.md5(t.encode()).hexdigest()] for t in texts
           if hashlib.md5(t.encode()).hexdigest() in cache]
    return np.array(mat, dtype=np.float64) if mat else np.zeros((0, 1))


# ---------------- 单次运行的分析 ----------------
def analyze(path, dry=False, label=""):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    ok = [r for r in rows if r.get("task")]
    tasks = [r["task"] for r in ok]
    pkgs = [p.lower() for r in ok for p in (r.get("packages") or [])]

    print("\n" + "=" * 66)
    print("%s  %s" % (label or os.path.basename(path), "（%d 轮，%d 个任务，%d 次推荐）"
                      % (len(ok), len(tasks), len(pkgs))))
    print("=" * 66)

    # ---- 口径 B：包分布 ----
    cnt = collections.Counter(pkgs)
    uniq = len(cnt)
    total = len(pkgs)
    reuse = 100 * (1 - uniq / max(total, 1))
    H = -sum((c / total) * math.log(c / total) for c in cnt.values()) if total else 0
    eff = math.exp(H) if total else 0
    print("\n[口径 B] 包分布")
    print("  唯一包 %d / 推荐次数 %d　复用率 %.1f%%" % (uniq, total, reuse))
    print("  Shannon 熵 H=%.3f　有效包数 e^H=%.1f（相当于只有这么多包在被真正使用）" % (H, eff))
    print("  Top5：%s" % ", ".join("%s×%d" % (k, v) for k, v in cnt.most_common(5)))

    if dry:
        return {"label": label, "tasks": len(tasks), "pkgs": total,
                "uniq": uniq, "reuse": reuse, "H": H, "eff": eff, "dry": True}

    # ---- 口径 A：任务文本 DBSCAN ----
    X = embed_texts(tasks)
    if len(X) != len(tasks):
        print("\n⚠️ 有 %d 条任务缺少 embedding，口径 A 只在前 %d 条上计算"
              % (len(tasks) - len(X), len(X)))
        tasks = tasks[:len(X)]
    Xn = l2norm(X)
    grid = []
    print("\n[口径 A] 任务文本 DBSCAN（论文口径：DI = 簇数 + 噪声点）")
    print("  注意：论文的 ε=0.1/0.2/0.3 是在 text-embedding-3-small(1536d) 上调的；")
    print("        我们用的是 qwen3.7-text-embedding-flash(1024d)，距离尺度不同，")
    print("        因此这里把 ε 一路扫到 0.9，先找到这个空间里真正发生聚类的区间。")
    print("  %-5s %-5s %-7s %-7s %-7s %-7s" % ("eps", "minS", "簇数", "噪声", "DI", "DI/n"))
    for eps in [round(0.1 * i, 1) for i in range(1, 10)]:
        for minS in (1, 3, 5):
            lab = dbscan_cosine(Xn, eps, minS)
            m = metrics_for(lab)
            m.update(eps=eps, minS=minS, ratio=m["DI"] / max(m["n"], 1))
            grid.append(m)
            if minS == 3:
                print("  %-5.1f %-5d %-7d %-7d %-7d %.2f"
                      % (eps, minS, m["clusters"], m["noise"], m["DI"], m["ratio"]))

    # ---- 口径 C：簇层面的重复包 ----
    print("\n[口径 C] 重复包簇比例（DI 虚高的直接证据）")
    rep = []
    # 在"真正产生聚类"的区间上评估：选簇数最多的几个 eps
    cand = sorted({g["eps"] for g in grid if g["minS"] == 3 and g["clusters"] >= 2})[-3:] or [0.3]
    for eps in cand:
        minS = 3
        lab = dbscan_cosine(Xn, eps, minS)
        dom, sizes = {}, {}
        for ci in set(lab.tolist()) - {-1}:
            idx = np.where(lab == ci)[0]
            pc = collections.Counter(pkgs[i] for i in idx if i < len(pkgs))
            dom[ci] = pc.most_common(1)[0][0] if pc else None
            sizes[ci] = len(idx)
        vals = [v for v in dom.values() if v]
        dup = len(vals) - len(set(vals))
        ratio = 100 * dup / max(len(vals), 1)
        rep.append((eps, minS, len(vals), dup, ratio))
        print("  eps=%.1f minS=%d：%d 个簇，%d 个簇的主导包与其他簇重复 → **%.0f%%**"
              % (eps, minS, len(vals), dup, ratio))

    return {"label": label, "tasks": len(tasks), "pkgs": total, "uniq": uniq,
            "reuse": reuse, "H": H, "eff": eff, "dry": False,
            "grid": grid, "dup": rep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--files", nargs="*", default=None)
    args = ap.parse_args()

    files = args.files or [
        os.path.join(HERE, "runs", "recomb_20261107_165457.jsonl"),   # qwen3.7-flash 300 轮
        os.path.join(HERE, "runs", "recomb_20261107_204745.jsonl"),   # DeepSeek-V3 200 轮
    ]
    files = [f for f in files if os.path.exists(f)]
    labels = {0: "qwen3.7-flash 300 轮", 1: "DeepSeek-V3 200 轮"}

    results = [analyze(f, dry=args.dry_run, label=labels.get(i, "")) for i, f in enumerate(files)]

    out = os.path.join(HERE, "reports", "L1_diversity.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# L1 · 三种对比口径的多样性对比\n\n")
        f.write("| 运行 | 任务数 | 推荐次数 | 唯一包 | 复用率 | 有效包数 e^H |\n|---|---|---|---|---|---|\n")
        for r in results:
            f.write("| %s | %d | %d | %d | %.1f%% | %.1f |\n"
                    % (r["label"], r["tasks"], r["pkgs"], r["uniq"], r["reuse"], r["eff"]))
        f.write("\n## 口径 A：任务文本 DBSCAN（论文口径）\n\n")
        for r in results:
            if r.get("dry"):
                continue
            f.write("### %s\n\n| eps | minS | 簇数 | 噪声点 | DI |\n|---|---|---|---|---|\n" % r["label"])
            for g in r["grid"]:
                f.write("| %.1f | %d | %d | %d | **%d** |\n" % (g["eps"], g["minS"], g["clusters"], g["noise"], g["DI"]))
            f.write("\n")
        f.write("\n## 口径 C：重复包簇比例\n\n")
        for r in results:
            if r.get("dry"):
                continue
            f.write("### %s\n\n| eps | minS | 簇数 | 主导包重复的簇数 | 重复率 |\n|---|---|---|---|---|\n" % r["label"])
            for eps, minS, nc, dup, ratio in r["dup"]:
                f.write("| %.1f | %d | %d | %d | **%.0f%%** |\n" % (eps, minS, nc, dup, ratio))
            f.write("\n")
    print("\n已写入：%s" % out)


if __name__ == "__main__":
    main()
