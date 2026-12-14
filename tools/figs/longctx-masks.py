# -*- coding: utf-8 -*-
# 长上下文压缩：六种注意力掩码。16 个 query × 16 个 key，示意各条路线「一个 query 到底读哪些位置」。
# 用法：python3 tools/figs/longctx-masks.py
import os
import _kit
from _kit import *

_kit.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "images", "longctx")
os.makedirs(_kit.OUT, exist_ok=True)

W, H = 720, 520
N = 16          # token 数
C = 9.5         # 格边长
G = 1.5         # 格子间距
S = C + G       # 步长
PW = N * S      # 每个面板的矩阵宽度 142.4
COLW = 240      # 三列布局宽度
PADX = 6
ROWY = [52, 286]  # 两行矩阵的顶部 y


def panel(x, y, title, note, fill_fn, tag=None):
    b = []
    b.append(t(x, y - 11, title, 9.5, INK, w="600"))
    if tag:
        b.append(t(x + PW, y - 11, tag, 8, MUT, "end", fam=MONO))
    # 单元格边界（只画分隔线，不画底）
    for i in range(N + 1):
        b.append(rule(x + i * S, y, x + i * S, y + PW, HAIR, 0.6, op=0.55))
        b.append(rule(x, y + i * S, x + PW, y + i * S, HAIR, 0.6, op=0.55))
    for q in range(N):
        for k in range(N):
            v = fill_fn(q, k)
            if not v:
                continue
            cx, cy = x + k * S, y + q * S
            if v == "sel":
                b.append(rect(cx, cy, C, C, SIG, SIG, 0.55))
            elif v == "read":
                b.append(rect(cx, cy, C, C, "none", INK, 0.28))
            elif v == "local":
                b.append(rect(cx, cy, C, C, "none", MUT, 0.24))
    # 因果边界 q = k，从左上到右下
    b.append(rule(x, y, x + PW, y + PW, MUT, 0.7, "3 3", op=0.5))
    b.append(t(x, y + PW + 14, note[0], 7.5, MUT))
    b.append(t(x, y + PW + 25, note[1], 7.5, MUT))
    return b


# 1. 全注意力：因果下三角
def dense(q, k):
    return "read" if k <= q else None


# 2. 滑动窗口 W=4：只看最近 4 个（含自己）
def window(q, k):
    return "local" if q - 3 <= k <= q else None


# 3. 分块局部：4 个 token 一块，块内因果
def chunked(q, k):
    return "local" if k <= q and k // 4 == q // 4 else None


# 4. token 级 top-k：每行选 3 个散点（最近 token 必选，另两个伪随机）
def dsa(q, k):
    picks = {q}
    for a, b in ((37, 11), (53, 7), (29, 19)):
        if len(picks) == 3:
            break
        picks.add((q * a + b) % (q + 1))
    return "sel" if k in picks else None


# 5. 块级 top-k：每行读一个更早的块（4 个 token 对齐），块内全读
def qsa(q, k):
    b = max(0, q // 4 - 1)
    return "sel" if k // 4 == b and k <= q else None


# 6. 线性状态：所有 query 读同一个常数大小的状态，历史不进 KV
def linear(q, k):
    return "sel" if k == 0 else None


b = []
b.append(t(PADX, 13, "一个 query 能读哪些位置。16 个 token，斜线左下方是因果可见区；颜色表示读到，空白表示不可见。", 8.5, MUT))

specs = [
    ("全注意力", "看全部前缀", "KV 随 L 线性增长", dense, None),
    ("滑动窗口", "只看最近 4 个", "Mistral 7B / Qwen2.5-VL 视觉塔", window, "W=4"),
    ("分块局部（块内因果）", "跨块依赖交给全局层", "Llama 4 iRoPE：3 局部 + 1 全局 NoPE", chunked, "chunk=4"),
    ("token 级 top-k", "每 query 选 k 个散点", "DeepSeek V3.2 DSA：k=2048", dsa, "k=3"),
    ("块级 top-k", "按 4 token 一块选，块内全读", "Qwen4 QSA：选 512 块 = 2048 token", qsa, "k=1 块"),
    ("线性状态", "历史压进固定状态，不带 KV", "Qwen3-Next GDN / Kimi Linear KDA", linear, "state"),
]
for i, (title, n1, n2, fn, tag) in enumerate(specs):
    col, row = i % 3, i // 3
    b = b + panel(PADX + col * COLW, ROWY[row], title, (n1, n2), fn, tag=tag)

# 坐标说明与图例
ly = 508
b.append(t(PADX, ly, "query ↓（越往下越新）    key →（越往右越新）", 8, MUT))
lx = 306
b.append(rect(lx, ly - 8, 9, 9, "none", INK, 0.28))
b.append(t(lx + 14, ly, "读到", 8, MUT))
b.append(rect(lx + 48, ly - 8, 9, 9, SIG, SIG, 0.55))
b.append(t(lx + 62, ly, "被选中（有索引开销）", 8, MUT))
b.append(rect(lx + 178, ly - 8, 9, 9, "none", HAIR, 0.6))
b.append(t(lx + 192, ly, "不可见", 8, MUT))

save("longctx-masks.svg", svg(W, H, b, "六种长上下文注意力掩码：全注意力、滑动窗口、分块局部、token 级 top-k、块级 top-k、线性状态"))