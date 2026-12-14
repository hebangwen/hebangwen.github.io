# -*- coding: utf-8 -*-
# 章节小图：放在文章对应小节的标题下面，内容复用 _insets.py（与完整架构图同源）
# 用法：python3 tools/figs/qwen4-sections.py
from _kit import *
from _insets import at, H, H_WIDE, attn, qsa, moe, gr, ngram

W, PAD_T, PAD_B = 720, 12, 8
FIGS = [
    # 文件名,               函数,  高度键,  标题（给 <title>/alt 用）
    ("qwen4-qsa.svg",       qsa,   "qsa",   "QSA：4 个 token 合成一块，块级打分后只对选中的块做注意力"),
    ("qwen4-gdn-qsa.svg",   attn,  "attn",  "GDN 与 QSA 的分工：固定大小的状态 vs 线性增长的 KV cache"),
    ("qwen4-gr.svg",        gr,    "gr",    "Gated Residual：四条分支，读门作用在旧状态，写门作用在层输出"),
    ("qwen4-ngram.svg",     ngram, "ngram", "N-gram Embedding：三元组哈希到 16 张子表，各取一行并入第 3 层"),
    ("qwen4-moe.svg",       moe,   "moe",   "MoE：512 个专家里选 10 个，另有 1 个共享专家"),
]
for name, fn, key, title in FIGS:
    body, defs = fn(W - 2)  # 左右各留 1px，免得描边和文字被裁
    h = H_WIDE.get(key, H[key])
    save(name, svg(W, PAD_T + h + PAD_B, [at(body, 1, PAD_T)], title, defs))
