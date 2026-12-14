# -*- coding: utf-8 -*-
# 配图：π0.5 与 MM-DiT 的可见性矩阵、以及一个 block 里谁共享谁分流
# 用法：python3 tools/figs/joint-attn.py
import os
import _kit as K
from _kit import INK, MUT, HAIR, SIG, WASH, MONO, SANS, n, t, rule, rect, box, arw, svg, save

K.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "images", "joint-attn")
os.makedirs(K.OUT, exist_ok=True)

C = 22          # 一格
N = 13          # 13 组 token
XM = 68         # 左图矩阵左边界
XR = 410        # 右图矩阵左边界
Y0 = 74         # 矩阵上边界
GAP = 56        # 行标签宽度
H_M = N * C     # 矩阵边长 286


def vtext(x, y, s, size=9, fill=MUT, fam=MONO, w="400"):
    """竖排（-90 度）文字，用于行标签。"""
    return (f'<text x="0" y="0" transform="translate({n(x)},{n(y)}) rotate(-90)" font-family="{fam}" '
            f'font-size="{size}" fill="{fill}" text-anchor="middle" font-weight="{w}">{K.esc(s)}</text>')


def grid(x0, y0, groups):
    """画 13×13 的格线；组边界加重。返回 (body, 组起点列表)。"""
    b, edges, acc = [], [0], 0
    for _, cnt in groups:
        acc += cnt
        edges.append(acc)
    for i in range(N + 1):
        c = MUT if i in edges else HAIR
        sw = 1 if i in edges else 0.5
        op = 1 if i in edges else 0.8
        b.append(rule(x0 + i * C, y0, x0 + i * C, y0 + H_M, c, sw, op=op))
        b.append(rule(x0, y0 + i * C, x0 + H_M, y0 + i * C, c, sw, op=op))
    return b, edges


def cells(x0, y0, vis):
    """可见格填半透明墨；vis(r, c) -> bool。"""
    b = []
    for r in range(N):
        for c in range(N):
            if vis(r, c):
                b.append(rect(x0 + c * C + 0.6, y0 + r * C + 0.6, C - 1.2, C - 1.2, "none", WASH, 0.20))
    return b


def axis_labels(x0, y0, groups, letters):
    """上下左右四组字母标签。"""
    b, start = [], 0
    for (name, cnt), L in zip(groups, letters):
        mid = x0 + (start + cnt / 2) * C
        b.append(t(mid, y0 - 6, L, 8, MUT, "middle", fam=MONO))
        b.append(vtext(x0 - 8, y0 + (start + cnt / 2) * C, L))
        start += cnt
    return b


def legend(x0, x1, y, rows, size=7.5):
    out = []
    for i, (k, txt, num) in enumerate(rows):
        yy = y + i * 12
        out.append(t(x0, yy, k, size, MUT, fam=MONO))
        out.append(t(x0 + 14, yy, txt, size, INK))
        if num:
            out.append(t(x1, yy, num, size, MUT, "end", fam=MONO))
    return out


# ---------------- 图 1：可见性矩阵 ----------------
b = []

# 左：π0.5
b.append(t(12, 22, "π0.5（π0 家族）", 10.5, INK, w="600"))
b.append(t(12, 36, "3 段 · 块间因果", 8, MUT))
gl = [("P", 6), ("F", 3), ("A", 4)]
g1, _ = grid(XM, Y0, gl)
b += g1
b += axis_labels(XM, Y0, gl, ["P", "F", "A"])


def vis_pi05(r, c):
    if r < 6:                      # 前缀：全双向
        return c < 6
    if r < 9:                      # FAST：看前缀 + 自己之前的
        return c < 6 or 6 <= c <= r
    return c < 6 or c >= 9         # 动作专家：看前缀 + 整块 chunk


b += cells(XM, Y0, vis_pi05)
# 两处禁令
b.append(t(XM + 6 * C + 1.5 * C, Y0 + 9 * C + 2 * C + 4.5, "✕", 13, SIG, "middle"))
b.append(t(XM + 9 * C + 2 * C, Y0 + 6 * C + 1.5 * C + 4.5, "✕", 13, SIG, "middle"))
# FAST 块内部的阶梯是逐 token 因果
b.append(t(XM + 6 * C + 2.3 * C, Y0 + 6 * C + 1.15 * C, "因果", 6.5, MUT, "middle"))

# 右：MM-DiT
b.append(t(XR - GAP + 12, 22, "MM-DiT（SD3 / FLUX 前段）", 10.5, INK, w="600"))
b.append(t(XR - GAP + 12, 36, "2 段 · 全双向", 8, MUT))
gr = [("T", 4), ("I", 9)]
g2, _ = grid(XR, Y0, gr)
b += g2
b += axis_labels(XR, Y0, gr, ["T", "I"])
b += cells(XR, Y0, lambda r, c: True)

XL = XM + H_M          # 左图右边界
XR_ = XR + H_M         # 右图右边界

# 图例
b += legend(XM, XL, Y0 + H_M + 26, [
    ("P", "前缀：3 路相机 patch + 指令 + 状态文本", "≈ 850"),
    ("F", "FAST 动作 token，逐 token 自回归", "数十"),
    ("A", "动作专家 chunk：50 步 × 32 维", "50"),
])
b += legend(XR, XR_, Y0 + H_M + 26, [
    ("T", "文本 embedding：CLIP-L/G 77 + 77", "154"),
    ("I", "图像 latent patch：1024² / 16", "4096"),
    ("", "文本侧不加位置编码，图像侧 2D 正弦", ""),
])

# 页脚
b.append(rule(12, Y0 + H_M + 74, 708, Y0 + H_M + 74, HAIR, 0.8))
b.append(t(12, Y0 + H_M + 88,
           "一格 = 一组 token，不按比例。左图 ✕：前缀读不到动作，动作专家读不到 FAST 块。",
           7.5, MUT))

save("joint-mask.svg", svg(720, Y0 + H_M + 98, b,
                          "可见性矩阵：π0.5 的三段式块间因果 vs MM-DiT 的全双向"))

# ---------------- 图 2：一个 block 里谁共享、谁分流 ----------------
b = []
BW, GX = 186, 232

# 两条流
b.append(t(12, 18, "流 A · 图像 patch + 文本", 8.5, INK, w="600"))
b.append(t(GX, 18, "流 B · 带噪动作 50 × 32", 8.5, INK, w="600"))

rows = [
    (30, "RMSNorm  A", "RMSNorm  B  ·  adaRMS(t)"),
    (62, "W_qkv  A", "W_qkv  B"),
    (132, "W_o  A", "W_o  B"),
    (164, "SwiGLU  A", "SwiGLU  B"),
]
for y, la, lb in rows:
    b.append(box(12, y, BW, 24, la, 8, HAIR))
    b.append(box(GX, y, BW, 24, lb, 8, HAIR))

# 共享的一步
b.append(rect(12, 94, GX + BW - 12, 30, SIG))
b.append(t(24, 104, "concat K / V  →  一个 softmax  →  按流切回", 8, SIG, w="600"))
b.append(t(24, 116, "KV 池 = 850 + 50；只有这一步是「联合」的", 7.5, MUT))

for y in (54, 124, 156):
    b.append(arw(12 + BW / 2, y, 12 + BW / 2, y + 8, MUT, head=2.6))
    b.append(arw(GX + BW / 2, y, GX + BW / 2, y + 8, MUT, head=2.6))
b.append(arw(12 + BW / 2, 86, 12 + BW / 2, 94, MUT, head=2.6))
b.append(arw(GX + BW / 2, 86, GX + BW / 2, 94, MUT, head=2.6))
b.append(arw(12 + BW / 2, 124, 12 + BW / 2, 132, MUT, head=2.6))
b.append(arw(GX + BW / 2, 124, GX + BW / 2, 132, MUT, head=2.6))

# 右侧清单
LX = 444
b.append(rule(LX, 12, LX, 200, HAIR, 0.8))
b.append(t(LX + 12, 24, "分流：两套权重", 8.5, INK, w="600"))
b.append(t(LX + 12, 38, "norm · QKV · O · FFN · 词表", 7.5, MUT))
b.append(t(LX + 12, 50, "参数 ≈ 2 × 单流，激活 ≈ 1 × 单流", 7.5, MUT))
b.append(t(LX + 12, 74, "共享：一次计算", 8.5, INK, w="600"))
b.append(t(LX + 12, 88, "KV 池 · softmax 分母 · 位置轴", 7.5, MUT))
b.append(t(LX + 12, 100, "token 只过自己那一套，却能被对方读到", 7.5, MUT))
b.append(t(LX + 12, 124, "特例", 8.5, INK, w="600"))
b.append(t(LX + 12, 138, "单流 DiT = 把两套换成一套", 7.5, MUT))
b.append(t(LX + 12, 150, "SD3 §4 原话，联合注意力不变", 7.5, MUT))
b.append(rule(LX, 166, 708, 166, HAIR, 0.8))
b.append(t(LX + 12, 182, "π0.5 与 MM-DiT 都落在这张接线图上", 7.5, INK))
b.append(t(LX + 12, 194, "差别只在 mask 与位置轴", 7.5, MUT))

save("joint-block.svg", svg(720, 216, b, "一个 block 的接线：权重分流、KV 池共享"))
