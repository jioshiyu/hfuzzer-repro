# -*- coding: utf-8 -*-
"""把所有章节拼成一份完整初稿，并统计字数。"""

import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

ORDER = [
    ("论文初稿_首尾_摘要与结论.md", None),          # 摘要 + 第1章 + 第6章（需拆分）
    ("论文初稿_第2章_相关工作.md", None),
    ("论文初稿_第3章_方法.md", None),
    ("论文初稿_第4章_结果.md", None),
    ("论文初稿_第5章_讨论.md", None),
]


def read(name):
    return io.open(os.path.join(HERE, name), encoding="utf-8").read()


def cjk_len(s):
    """粗略字数：中日韩字符逐字计，连续西文单词计 1。"""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", s))
    words = len(re.findall(r"[A-Za-z0-9_]+", s))
    return cjk, words


def main():
    head = read("论文初稿_首尾_摘要与结论.md")
    # 拆分：摘要部分 / 第1章 / 第6章
    i1 = head.index("# 第 1 章 绪论")
    i6 = head.index("# 第 6 章 结论与未来工作")
    abstract = head[:i1].strip()
    ch1 = head[i1:i6].strip()
    ch6 = head[i6:].strip()

    parts = [abstract, ch1,
             read("论文初稿_第2章_相关工作.md").strip(),
             read("论文初稿_第3章_方法.md").strip(),
             read("论文初稿_第4章_结果.md").strip(),
             read("论文初稿_第5章_讨论.md").strip(),
             ch6,
             read("论文初稿_参考文献.md").strip()]

    body = "\n\n---\n\n".join(parts)
    out = os.path.join(HERE, "论文初稿_全文.md")
    io.open(out, "w", encoding="utf-8").write(body + "\n")

    cjk, words = cjk_len(body)
    print("已生成：%s" % out)
    print("总字符 %d；中文 %d 字；西文词 %d 个；估算篇幅 ≈ %d 字（中文计）"
          % (len(body), cjk, words, cjk + words // 2))
    print()
    print("章节字数（中文计）：")
    for name, _ in ORDER:
        pass
    for label, text in (("摘要", abstract), ("第1章 绪论", ch1),
                        ("第2章 相关工作", parts[2]), ("第3章 方法", parts[3]),
                        ("第4章 结果", parts[4]), ("第5章 讨论", parts[5]),
                        ("第6章 结论", ch6)):
        c, w = cjk_len(text)
        print("  %-16s %5d 字（+%d 西文词）" % (label, c, w))


if __name__ == "__main__":
    main()
