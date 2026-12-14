# -*- coding: utf-8 -*-
# 规格表图：一行一个量，能按比例就按比例；左侧编号 + 名称，右侧图形
# 用法：python3 tools/figs/qwen4-spec.py
from _kit import *

b, defs = [], ""
X0, GW = 120, 592
X1 = X0 + GW
HEIGHTS = [72, 76, 100, 88, 88, 68, 104]
NAMES = ["参数", "层与残差", "维度与头", "位置编码", "专家", "上下文", "视觉"]
ys, y = [], 44
for h in HEIGHTS:
    ys.append(y)
    y += h
END = y

b.append(t(0, 20, "Qwen3.8-Flash-Next 规格", 15, INK, w="600"))
b.append(t(720, 20, "Qwen4 架构预览", 10, MUT, "end"))
b.append(rule(0, 30, 720, 30, INK, 1, op=0.35))
for i, (r, nm) in enumerate(zip(ys, NAMES)):
    b.append(rule(0, r, 720, r, HAIR, 1))
    b.append(t(0, r + 20, f"{i+1:02d}", 8, MUT, fam=MONO))
    b.append(t(0, r + 34, nm, 10, INK, w="600"))


def mono(x, y, s, fill=INK, anchor="start", size=8.5, w="400"):
    return t(x, y, s, size, fill, anchor, w, MONO)


# ---- 01 参数：125B + 51B，6B 激活
r = ys[0]
cut = X0 + GW * 125 / 176
b.append(rect(X0, r + 14, cut - X0, 22, "none", INK, 0.22))
b.append(rect(cut, r + 14, X1 - cut, 22, SIG, SIG, 0.12))
b.append(t((X0 + cut) / 2, r + 29, "125B 主模型", 9.5, INK, "middle", "600"))
b.append(t((cut + X1) / 2, r + 29, "51B 查表", 9.5, SIG, "middle", "600"))
b.append(rule(X0, r + 46, X0 + GW * 6 / 176, r + 46, SIG, 3))
b.append(mono(X0 + GW * 6 / 176 + 8, r + 49, "6B / token 参与计算", SIG))
b.append(t(X1, r + 49, "51B 不参与矩阵乘 · 常驻 DDR5", 8.5, MUT, "end"))

# ---- 02 层与残差：48 格（每 4 格一个 QSA）+ MTP；残差 ×4
r = ys[1]
pit = 11
for i in range(48):
    q = i % 4 == 3
    b.append(rect(X0 + i * pit, r + 14, 9, 16, "none", SIG if q else INK, 1 if q else 0.22))
mx = X0 + 48 * pit + 10
b.append(rect(mx, r + 14, 9, 16, MUT, None, 0, 0.8, "2 1.6"))
b.append(t(mx + 4.5, r + 42, "MTP", 8, MUT, "middle"))
for k in range(4):
    b.append(rule(X0, r + 40 + k * 3.4, X0 + 48 * pit - 2, r + 40 + k * 3.4, HAIR, 0.8))
b.append(t(X0 + 48 * pit + 4, r + 54, "×4", 8, MUT, fam=MONO))
b.append(t(X0, r + 62, "36 层 GDN · 12 层 QSA（3 : 1）· 残差流 ×4（HC4）", 8.5, MUT))

# ---- 03 维度与头：横条按同一比例尺（2560 → 满宽）
r = ys[2]
sc = GW / 2560
for i, (v, nm) in enumerate([(2560, "hidden"), (640, "专家中间维"), (256, "attention head"), (128, "GDN head")]):
    by = r + 14 + i * 15
    w = v * sc
    b.append(rect(X0, by, w, 10, "none", INK, 0.22))
    if w > 400:
        b.append(mono(X0 + 8, by + 8, f"{v}", INK, "start", 8.5, "600"))
        b.append(t(X0 + 8 + 30, by + 8, nm, 8.5, MUT))
    else:
        b.append(mono(X0 + w + 8, by + 8, f"{v}", INK, "start", 8.5, "600"))
        b.append(t(X0 + w + 8 + len(str(v)) * 5.2 + 6, by + 8, nm, 8.5, MUT))
hy = r + 14 + 4 * 15 + 6
for g in range(2):
    gx = X0 + g * 140
    for i in range(12):
        b.append(rect(gx + i * 9, hy, 7, 10, "none", INK, 0.22))
    b.append(rect(gx + 12 * 9 + 4, hy, 7, 10, SIG, SIG, 0.85))
b.append(t(X0 + 290, hy + 8, "24 Q / 2 KV · 每 12 个 Q 共享 1 组 KV", 8.5, MUT))

# ---- 04 位置编码：256 维 head 里只旋转前 64 维；mRoPE 把 32 个频率对切成 11/11/10
r = ys[3]
rw = GW * 64 / 256
b.append(rect(X0, r + 14, GW, 16, "none", INK, 0.22))
b.append(rect(X0, r + 14, rw, 16, SIG, SIG, 0.18))
b.append(mono(X0 + rw / 2, r + 26, "64 旋转", SIG, "middle", 8.5, "600"))
b.append(t(X0 + rw + (GW - rw) / 2, r + 26, "192 不旋转", 8.5, MUT, "middle"))
xx = X0
for nm, v in (("t", 11), ("h", 11), ("w", 10)):
    w = rw * v / 32
    b.append(rect(xx, r + 40, w, 12, INK, INK, 0.22, 0.8))
    b.append(mono(xx + w / 2, r + 49, f"{nm} {v}", INK, "middle", 7.5))
    xx += w
b.append(t(X0 + rw + 8, r + 49, "mRoPE：32 个频率对按 时间 / 高 / 宽 分配", 8.5, MUT))
b.append(t(X0, r + 70, "部分旋转 25%（64 / 256 维）", 8.5, MUT))
b.append(mono(X1, r + 70, "θ = 1e7", INK, "end", 9.5))

# ---- 05 专家：512 个点，被选中的 10 个
r = ys[4]
picked = {(0, 5), (1, 23), (2, 41), (3, 12), (4, 33), (5, 17), (6, 8), (6, 45), (7, 29), (7, 60)}
pw = GW / 64
d, f = dotfield(X0, r + 14, 64, 8, pw, 6, 6.5, 4.2, "ex", picked)
defs += d
b.append(f)
b.append(t(X0, r + 78, "top-10 + 1 共享 · 每专家 3 × 2560 × 640 ≈ 4.9M · 每层 512 个 ≈ 2.52B", 8.5, MUT))
b.append(mono(X1, r + 78, "10 / 512", SIG, "end", 9.5, "600"))

# ---- 06 上下文：线性比例，原生 262,144 → YaRN 外推到 1,000,000
r = ys[5]
nw = GW * 262144 / 1e6
b.append(rect(X0, r + 14, nw, 12, SIG, SIG, 0.28))
b.append(rule(X0 + nw + 6, r + 20, X1, r + 20, HAIR, 1, "3 2"))
b.append(t((X0 + nw + X1) / 2, r + 15, "YaRN × 3.8", 8.5, MUT, "middle"))
b.append(mono(X0, r + 42, "262,144 原生", SIG, "start", 9))
b.append(mono(X1, r + 42, "1,000,000", MUT, "end", 9))
b.append(mono(X1, r + 56, "KV 24.6 GB", SIG, "end", 8.5))

# ---- 07 视觉：patch 16，2×2 合并成 1 个 token；27 层 × 1152 维
r = ys[6]
for i in range(6):
    for j in range(6):
        b.append(rect(X0 + j * 10, r + 14 + i * 10, 10, 10, HAIR, None, 0, 0.7))
b.append(rect(X0 + 20, r + 34, 20, 20, SIG, None, 0, 1))
b.append(rule(X0 + 66, r + 44, X0 + 90, r + 44, MUT, 0.8))
b.append(rect(X0 + 96, r + 34, 20, 20, SIG, SIG, 0.35))
b.append(t(X0 + 124, r + 41, "1 个 visual token", 8.5, MUT))
b.append(t(X0 + 124, r + 53, "= 32 × 32 像素", 8.5, MUT))
b.append(t(X0, r + 84, "patch 16 · 2×2 合并", 8.5, MUT))
vx = X0 + 300
vp = 266.4 / 27
for i in range(27):
    b.append(rect(vx + i * vp, r + 14, vp - 3, 24, "none", INK, 0.22))
b.append(t(vx, r + 52, "27 层 ViT", 8.5, MUT))
b.append(rect(vx, r + 62, 1152 * sc, 10, "none", INK, 0.22))
b.append(mono(vx + 1152 * sc + 8, r + 70, "1152", INK, "start", 8.5, "600"))
b.append(t(vx, r + 90, "hidden 1152（与 03 同一比例尺）", 8.5, MUT))

# ---- 页脚
b.append(rule(0, END + 6, 720, END + 6, INK, 1, op=0.35))
b.append(t(0, END + 24, "词表 248,320 × 2560 ≈ 0.64B；每个专家 3 × 2560 × 640 ≈ 4.9M", 9, MUT))
b.append(t(720, END + 24, "48 层 × 2.52B ≈ 121B + 其余 ≈ 125B", 9, MUT, "end"))
b.append(rect(0, END + 36, 8, 8, SIG, SIG, 0.5))
b.append(t(14, END + 44, "蓝色只标有代价的地方：KV、被选中的专家、查表参数", 8.5, MUT))

save("qwen4-spec.svg", svg(720, END + 56, b, "Qwen3.8-Flash-Next 规格表图", defs))
