# -*- coding: utf-8 -*-
# 配图（rknn-toolkit2 issue #400 一文）：
#   pipeline.svg   改写发生在编译期，运行期只按层执行
#   k-split.svg    沿 K（输入通道）把 down_proj 切成 4 路的算法与层表数字
# 用法：python3 tools/figs/rknn-rs-conv.py
import os
import _kit as K
from _kit import INK, MUT, HAIR, SIG, SANS, MONO, t, rect, arw, svg, save

K.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                     "source", "images", "rknn-rs-conv")
os.makedirs(K.OUT, exist_ok=True)

b = []
b.append(t(14, 22, "编译期", 10, INK, w="600"))
b.append(t(470, 22, "运行期", 10, INK, w="600"))

b.append(rect(14, 32, 336, 84, HAIR, sw=0.9))
b.append(t(26, 54, "rknn-toolkit2", 9.5, INK, w="500"))
b.append(t(26, 72, "规则把 ReduceSum 改写成 Conv 层", 8.5, MUT))
b.append(t(26, 92, "librknnc 降低、量化，产出 .rknn", 8.5, MUT))

b.append(rect(470, 32, 236, 84, HAIR, sw=0.9))
b.append(t(482, 54, "librknnrt.so", 9.5, INK, w="500"))
b.append(t(482, 72, "载入 .rknn，按层执行", 8.5, MUT))
b.append(t(482, 92, "没有规则入口", 8.5, MUT))

b.append(arw(352, 74, 468, 74, MUT, head=4.5))
b.append(t(410, 66, "图在这里定死", 7.5, MUT, anchor="middle"))

b.append(t(14, 146, "disable_rules 关的是左半边的规则名；关掉之后 .rknn 里就是另一张图。", 8, INK))

save("pipeline.svg", svg(720, 162, b,
                         "编译期与运行期的分工：rknn-toolkit2 在 PC 上把 ReduceSum 改写成 Conv 层并产出 .rknn，librknnrt 只按层执行，没有规则入口"))


# ---------- k-split.svg：沿 K（输入通道）把 down_proj 切成 4 路。60px = 1024 通道，按比例画
U, X0, LX = 60, 14, 318          # 单位宽、左边距、右侧标注列
b = []

# 切分前
b.append(t(X0, 20, "切分前：一个 4096→1024 的 Conv", 10, INK, w="600"))
b.append(rect(X0, 34, 4 * U, 8, "none", INK, 0.22))
b.append(t(LX, 41.5, "x · K = 4096 个输入通道", 8.5, MUT))
b.append(rect(X0, 48, 4 * U, U, HAIR, INK, 0.08))
for i in (1, 2, 3):
    b.append(K.rule(X0 + i * U, 44, X0 + i * U, 48 + U + 4, SIG, 1, dash="3 2"))
b.append(arw(X0 + U / 2, 48 + U, X0 + U / 2, 121, MUT))
b.append(rect(X0, 122, U, 8, "none", INK, 0.22))
b.append(t(X0 + U + 8, 129.5, "y · 1024", 8.5, MUT))
b.append(t(LX, 62, "W · 1024 × 4096，宽是 K，高是输出通道", 8.5, MUT))
b.append(t(LX, 80, "Conv fc2 · 48,308 µs", 8.5, SIG, w="500"))
b.append(t(LX, 95, "MacUsage 17.36 % · RW 16,388 KB", 8.5, MUT))
b.append(t(LX, 110, "虚线是三条切线：K = 1024 / 2048 / 3072", 8.5, MUT))
b.append(K.tex(540, 74, r"y = Wx", 10, INK)[0])

b.append(K.rule(X0, 150, 706, 150, HAIR, 0.9))

# 切分后
b.append(t(X0, 172, "切分后：沿 K 切 4 路，各算各的，再相加", 10, INK, w="600"))
times = ["3,162", "3,193", "3,166", "3,119"]
usage = ["66.32", "65.68", "66.24", "67.24"]
P = U + 14
for i in range(4):
    x = X0 + i * P
    cx = x + U / 2
    b.append(rect(x, 186, U, 8, "none", INK, 0.22))
    b.append(rect(x, 200, U, U, SIG, INK, 0.08))
    b.append(t(cx, 218, "W" + "₀₁₂₃"[i], 9.5, INK, "middle", fam=MONO))
    b.append(t(cx, 236, times[i] + " µs", 7.5, INK, "middle", fam=MONO))
    b.append(t(cx, 249, usage[i] + " %", 7.5, MUT, "middle", fam=MONO))
    b.append(arw(cx, 200 + U, cx, 271, MUT))
    b.append(rect(x, 272, U, 8, "none", INK, 0.22))
    b.append(K.rule(cx, 280, cx, 292, HAIR))
c0, c3 = X0 + U / 2, X0 + 3 * P + U / 2
cm = (c0 + c3) / 2
b.append(K.rule(c0, 292, c3, 292, HAIR))
b.append(arw(cm, 292, cm, 307, MUT))
for j in range(4):
    b.append(rect(cm - U / 2, 308 + j * 8, U, 6, "none", INK, 0.22))
b.append(arw(cm, 340, cm, 352, MUT))
b.append(K.plus(cm, 360))
b.append(arw(cm, 367, cm, 381, MUT))
b.append(rect(cm - U / 2, 382, U, 8, "none", INK, 0.22))
b.append(t(cm + U / 2 + 8, 389.5, "y · 1024", 8.5, MUT))

b.append(t(LX, 193.5, "Split · 4 × 1024 · 1,397 µs", 8.5, MUT))
b.append(t(LX, 226, "Conv ×4 · 各 1024→1024", 8.5, INK, w="500"))
b.append(t(LX, 241, "框内：耗时与 MacUsage · RW 各 4,100 KB", 8.5, MUT))
b.append(t(LX, 279.5, "四路输出，各 (1,1024,1,1024)", 8.5, MUT))
b.append(t(LX, 326, "Concat · (1,1024,4,1024) · 1,327 µs", 8.5, MUT))
b.append(t(LX, 363, "ReduceSum · 落成 Conv(1×1024×4×1) · 1,117 µs", 8.5, MUT))
b.append(K.tex(540, 222, r"W = [\,W_0\;W_1\;W_2\;W_3\,]", 10, INK)[0])
b.append(K.tex(540, 250, r"y = \sum_{i=0}^{3} W_i x_i", 10, INK)[0])

b.append(K.rule(X0, 408, 706, 408, HAIR, 0.9))
b.append(t(X0, 427, "MLP 单帧 70,669 → 35,798 µs；fc2 一项 48,308 → 四段共 12,640 µs；总访存 36,884 → 59,420 KB（+61%）", 8.5, INK))

save("k-split.svg", svg(720, 440, b,
                        "沿 K 维切分 down_proj：4096 个输入通道切成 4 段，权重 1024×4096 切成 4 个 1024×1024，四路各自卷积后 Concat 再 ReduceSum 相加"))


# ---------- fix-2.5.0.svg：4 路 Conv 到求和这一段，2.3.2 与 2.5.0 各落成什么
b = []
BW, BH = 132, 26
CW, CG = 60, 10                  # 上方 4 个小 Conv 的宽与间距


def col(cx, title, steps):
    """steps: ('box', label, sub, strong) | ('edge', shape) | ('gap', text)"""
    out = [t(cx - 163, 20, title, 10, INK, w="600")]
    x0 = cx - (4 * CW + 3 * CG) / 2
    for i in range(4):
        x = x0 + i * (CW + CG)
        out.append(rect(x, 36, CW, BH, HAIR, INK, 0.08))
        out.append(t(x + CW / 2, 53, "Conv", 9.5, INK, "middle", "500"))
        out.append(K.rule(x + CW / 2, 36 + BH, x + CW / 2, 76, HAIR))
    out.append(K.rule(x0 + CW / 2, 76, x0 + 3 * (CW + CG) + CW / 2, 76, HAIR))
    out.append(arw(cx, 76, cx, 99, MUT))
    out.append(t(cx + 10, 92, "4 × 1×1024×1×1024", 8.5, MUT, fam=MONO))
    y = 100
    for s in steps:
        if s[0] == "box":
            c = SIG if s[3] else HAIR
            out.append(rect(cx - BW / 2, y, BW, BH, c, INK, 0.08))
            out.append(t(cx, y + 17, s[1], 9.5, SIG if s[3] else INK, "middle", "500"))
            if s[2]:
                out.append(t(cx + BW / 2 + 10, y + 17, s[2], 8.5, SIG if s[3] else MUT))
            y += BH
        elif s[0] == "gap":
            out.append(rect(cx - BW / 2, y, BW, BH, HAIR, dash="3 2"))
            out.append(t(cx, y + 17, s[1], 8.5, MUT, "middle"))
            y += BH
        else:
            out.append(arw(cx, y, cx, y + 30, MUT))
            out.append(t(cx + 10, y + 19, s[1], 8.5, MUT, fam=MONO))
            y += 31
    return out


b += col(177, "2.3.2：Conv 前多一个 Transpose", [
    ("box", "Concat", None, False),
    ("edge", "1×1024×4×1024"),
    ("box", "Transpose", "搬动拼好的整块张量", True),
    ("edge", "1×4×1024×1024"),
    ("box", "Conv", "weights 1×4×1×1", False),
    ("edge", "1×1×1024×1024"),
])
b += col(543, "2.5.0：Concat 直接接 Conv", [
    ("box", "Concat", None, False),
    ("edge", "1×1024×4×1024"),
    ("gap", "没有 Transpose"),
    ("edge", "1×1024×4×1024"),
    ("box", "Conv", "weights 1×1024×4×1", False),
    ("edge", "1×1024×1×1024"),
])
b.append(K.rule(360, 12, 360, 276, HAIR, 0.9))
b.append(K.rule(14, 290, 706, 290, HAIR, 0.9))
b.append(t(14, 309, "上排 4 个 Conv 各是 weights 1024×1024×1×1；下面那个 Conv 是 ReduceSum 改写出来的、权重全 1 的卷积。", 8.5, INK))
b.append(t(14, 325, "2.5.0 让 Transpose 可以和 ReduceSum 换位，Conv 前不再需要它。", 8.5, INK))

save("fix-2.5.0.svg", svg(720, 338, b,
                          "修复前后对比：4 个 1024→1024 的 Conv 经 Concat 拼成 1×1024×4×1024。2.3.2 在 Concat 之后插入 Transpose 转成 1×4×1024×1024 再接 1×4×1×1 的 Conv；2.5.0 里 Concat 直接接 weights 1×1024×4×1 的 Conv，没有 Transpose"))
