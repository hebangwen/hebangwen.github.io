# -*- coding: utf-8 -*-
# 长上下文压缩：每层历史怎么读。前 24 层示意，一格一层。
# 数据来自各家 config：Llama 4 no_rope_layers、Qwen3-Next full_attention_interval、
# Kimi K3 kda_layers/full_attn_layers、Qwen4 layer_types、DeepSeek V4 compress_ratios、GLM-5.2 indexer_types。
# 用法：python3 tools/figs/longctx-layers.py
import os
import _kit
from _kit import *

_kit.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "images", "longctx")
os.makedirs(_kit.OUT, exist_ok=True)

W, H = 720, 384
NL = 24          # 画多少层
X0 = 152         # 矩阵左边界
CW = 19.0        # 每层宽度
CH = 22          # 每层高度
GY = 34          # 第一行顶部
RH = 38          # 行距
TOPY = 58        # 第一行矩阵顶部

# 五种读法
STATE, LOCAL, CDENSE, SPARSE, SHARED, FULL = "state", "local", "cdense", "sparse", "shared", "full"
STYLE = {
    STATE:  (HAIR, 0.38, None),
    LOCAL:  (MUT, 0.22, None),
    CDENSE: (INK, 0.36, None),
    SPARSE: (SIG, 0.55, SIG),
    SHARED: (SIG, 0.22, None),
    FULL:   (INK, 0.82, None),
}
NAMES = {
    STATE: "常数状态（线性注意力，无 KV）",
    LOCAL: "局部窗口／分块（读 W）",
    CDENSE: "压缩后稠密（读 n/m）",
    SPARSE: "稀疏 top-k（读 k）",
    SHARED: "稀疏层共享 indexer（IndexShare）",
    FULL: "全注意力（读 n）",
}

ROWS = [
    ("Llama 4 Scout", "48 层 · GQA-8", [LOCAL, LOCAL, LOCAL, FULL], "3 局部 : 1 全局"),
    ("Qwen3-Next 80B", "48 层 · 3 GDN : 1 全注意力", [STATE, STATE, STATE, FULL], "GDN : 全注意力"),
    ("Kimi K3", "93 层 · 69 KDA + 24 MLA", [STATE, STATE, STATE, FULL], "KDA : MLA（NoPE）"),
    ("Qwen4-35B-A3B", "40 层 · 3 GDN : 1 QSA", [STATE, STATE, STATE, SPARSE], "GDN : QSA"),
    ("DeepSeek V4-Pro", "61 层 · CSA 4:1 + HCA 128:1", [CDENSE, CDENSE, SPARSE, CDENSE, SPARSE], "HCA : CSA + 滑窗"),
    ("GLM-5.2", "78 层 · 全层 MLA + DSA", [SPARSE, SPARSE, SPARSE, SHARED, SHARED, SHARED, SPARSE, SHARED, SHARED, SHARED, SPARSE, SHARED, SHARED, SHARED, SPARSE, SHARED, SHARED, SHARED, SPARSE, SHARED, SHARED, SHARED, SPARSE, SHARED], "1/4 层独立 indexer"),
    ("MiniMax-01", "80 层 · 7 Lightning : 1 Softmax", [STATE] * 7 + [FULL], "Lightning : Softmax"),
]

b = []
b.append(t(8, 16, "前 24 层，一格一层。颜色表示这一层怎么读历史；右侧是各家的实际层数与交错比例。", 8.5, MUT))
b.append(t(8, 30, "同一行按周期重复；24 格只取前 24 层，末层例外（如 Kimi K3 第 93 层、V4 第 61 层）未画。", 7.5, MUT))

for r, (model, spec, pattern, note) in enumerate(ROWS):
    y = TOPY + r * RH
    b.append(t(8, y + 9, model, 9.5, INK, w="600"))
    b.append(t(8, y + 21, spec, 7.2, MUT))
    # 层号标尺
    for i in range(NL):
        kind = pattern[i % len(pattern)]
        fill, op, stroke = STYLE[kind]
        b.append(rect(X0 + i * CW, y, CW - 1.2, CH, stroke or "none", fill, op, 0.8))
        if i % 4 == 0:
            b.append(t(X0 + i * CW + 1, y + CH + 9, str(i + 1), 6.5, MUT, fam=MONO))
    b.append(t(X0 + NL * CW + 10, y + 14, note, 7.5, MUT))

# 图例：两行，避免长标签挤在一起
ly = TOPY + len(ROWS) * RH + 14
for j, kind in enumerate((STATE, LOCAL, CDENSE, SPARSE, SHARED, FULL)):
    col, row = j % 3, j // 3
    lx = 8 + col * 240
    yy = ly + row * 18
    fill, op, stroke = STYLE[kind]
    b.append(rect(lx, yy - 8, 10, 10, stroke or "none", fill, op, 0.8))
    b.append(t(lx + 15, yy, NAMES[kind], 7.2, MUT))

save("longctx-layers.svg", svg(W, H, b, "七种长上下文模型的逐层注意力安排：前 24 层，颜色表示读历史的代价"))