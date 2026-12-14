# -*- coding: utf-8 -*-
# 完整架构图：左主干 + 右侧三块放大（A 注意力 / B MoE / C 参数账本）
# 用法：python3 tools/figs/qwen4-arch.py
from _kit import *
from _insets import at, H, attn, qsa, moe, gr, ngram

b = []
W_, H_ = 720, 850

# ---------- 页头
b.append(t(0, 20, "Qwen4 架构", 15, INK, w="600"))
b.append(t(0, 38, "Qwen3.8-Flash-Next · 125B + 51B · 48 层 · 6B 激活 / token", 9.5, MUT))
b.append(rule(0, 48, 720, 48, INK, 1))

# ---------- 主干
L, W = 92, 180
CX = L + W / 2
IX, IW = L + 10, W - 20          # block 内部的左边与宽度
BT = 104                         # block 框顶

b.append(t(CX, 64, "text tokens", 8, MUT, "middle"))
b.append(box(L, 68, W, 24, "Token embedding", 9.5))
b.append(t(L + W + 8, 84, "2560", 8, MUT, fam=MONO))
b.append(arw(CX, 92, CX, BT))

# block 内部（自上而下）
n1 = BT + 18                     # RMSNorm 1
ay, ah = BT + 40, 56             # 注意力
pl1 = ay + ah + 11               # ⊕ 1
n2 = ay + ah + 24                # RMSNorm 2
my, mh = n2 + 16 + 8, 78         # MoE
pl2 = my + mh + 11               # ⊕ 2
BB = pl2 + 9                     # block 框底

b.append(rect(L, BT, W, BB - BT, HAIR, WASH, 0.03))
b.append(t(L + 8, BT + 11, "× 48 block", 8, MUT))

b.append(box(IX, n1, IW, 16, "RMSNorm", 8))
b.append(arw(CX, n1 + 16, CX, ay))
gw = IW * 0.75
b.append(box(IX, ay, gw, ah, "GDN ×3", 10, SIG, SIG, 0.10, weight="600"))
b.append(box(IX + gw, ay, IW - gw, ah, "QSA", 8.5, SIG, SIG, 0.22, weight="600"))
b.append(rule(CX, ay + ah, CX, pl1 - 6.5, MUT))
b.append(plus(CX, pl1))
b.append(arw(CX, pl1 + 6.5, CX, n2))
b.append(box(IX, n2, IW, 16, "RMSNorm", 8))
b.append(arw(CX, n2 + 16, CX, my))
b.append(rect(IX, my, IW, mh, HAIR))
b.append(box(IX + 10, my + 10, 42, 15, "Router", 7.5))
for i in range(6):
    s = i in (1, 4)
    b.append(rect(IX + 62 + i * 15.5, my + 11, 11, 12, HAIR if not s else SIG,
                  SIG if s else WASH, 0.35 if s else 0.10))
b.append(t(CX, my + 48, "512 专家 · top-10 · 1 共享", 8.5, INK, "middle"))
b.append(t(CX, my + 62, "每层 2.52B", 8, MUT, "middle", fam=MONO))
b.append(rule(CX, my + mh, CX, pl2 - 6.5, MUT))
b.append(plus(CX, pl2))

# 残差流：×4 条并行线，在两个 ⊕ 处接回主干
LX0 = L + W + 12
for i in range(4):
    lx = LX0 + i * 3.6
    b.append(rule(lx, BT + 12, lx, pl2, HAIR, 0.8))
b.append(rule(CX, BT + 10, LX0, BT + 10, HAIR, 0.8))
b.append(arw(LX0, pl1, CX + 6.5, pl1, MUT, None, 0.8, 2.6))
b.append(arw(LX0, pl2, CX + 6.5, pl2, MUT, None, 0.8, 2.6))
b.append(f'<text x="{n(LX0+22)}" y="{n((BT+pl2)/2+16)}" font-family="{SANS}" font-size="8" fill="{MUT}" '
         f'text-anchor="start" transform="rotate(-90 {n(LX0+22)} {n((BT+pl2)/2+16)})">×4 残差</text>')

# 出口
b.append(arw(CX, BB, CX, BB + 10))
b.append(box(L, BB + 10, W, 16, "Final RMSNorm", 8))
b.append(arw(CX, BB + 26, CX, BB + 36))
b.append(box(L, BB + 36, W, 24, "Linear", 9.5))
b.append(t(L - 8, BB + 52, "248,320", 8, MUT, "end", fam=MONO))
b.append(arw(CX, BB + 60, CX, BB + 70))
b.append(box(L, BB + 70, W, 20, "logits", 8, MUT, color=MUT))

# ---------- 层标尺：48 刻线，每 4 层第 4 根是 QSA（3:1 按比例）
r0, r1_ = BT + 14, BB - 8
pitch = (r1_ - r0) / 48
for i in range(48):
    y = r0 + i * pitch
    q = i % 4 == 3
    if q:
        b.append(rect(L - 16, y, 12, pitch * 0.6, "none", SIG, 1))
    else:
        b.append(rect(L - 10, y, 6, pitch * 0.6, "none", HAIR, 1))
ly = r0 + 60
b.append(rect(0, ly, 8, 3, "none", HAIR, 1))
b.append(t(14, ly + 4, "GDN × 36", 8, MUT))
b.append(rect(0, ly + 14, 8, 3, "none", SIG, 1))
b.append(t(14, ly + 18, "QSA × 12", 8, SIG))

# ---------- 左边注记：上下文 + N-gram 表
b.append(t(0, 64, "上下文", 8, MUT))
b.append(t(0, 76, "262,144", 9, INK, fam=MONO))
b.append(t(0, 88, "YaRN → 1M", 8, MUT, fam=MONO))
b.append(box(0, BT - 2, 70, 46, None, dash="3 2"))
b.append(t(8, BT + 12, "N-gram 表", 8, INK, w="600"))
b.append(t(8, BT + 24, "51B · DDR5", 8, SIG, fam=MONO))
b.append(t(8, BT + 36, "仅第 3 层 → E", 8, MUT))
ty = r0 + 2 * pitch + pitch * 0.3
b.append(rule(70, ty, L - 13, ty, HAIR, 0.8, "3 2"))
b.append(f'<circle cx="{n(L-12)}" cy="{n(ty)}" r="1.8" fill="{SIG}"/>')

# ---------- 右侧放大块
AX, AW = 336, 382


def head(x, y, w, tag, text):
    return [t(x, y, tag, 10.5, SIG, w="600", fam=MONO), t(x + 18, y, text, 10.5, INK, w="600"),
            rule(x, y + 6, x + w, y + 6, HAIR, 1)]


# A / B / C / D / E 的内容在 _insets.py，章节小图复用同一份
defs = ""


def place(fn, x, y, w, tag, text):
    global defs
    body, d = fn(w)
    defs += d
    b.extend(head(x, y, w, tag, text))
    b.append(at(body, x, y))


place(attn, AX, 62, AW, "A", "注意力：3 层 GDN + 1 层 QSA")
b.append(rule(262, ay + 14, AX - 6, 74, HAIR, 0.8, "3 2"))

place(qsa, AX, 292, AW, "B", "QSA：先块级打分，再只算选中的块")
b.append(rule(262, ay + ah - 12, AX - 6, 298, HAIR, 0.8, "3 2"))

m0 = 470
place(moe, AX, m0, AW, "C", "MoE：512 选 10")
b.append(rule(262, my + mh / 2, AX - 6, m0 - 6, HAIR, 0.8, "3 2"))

DW = 322
place(gr, 0, 462, DW, "D", "Gated Residual：4 分支 · 读写门")
b.append(rule(289, pl2 + 4, 289, 462, HAIR, 0.8, "3 2"))

e0 = 604
place(ngram, AX, e0, AW, "E", "N-gram Embedding：16 张子表各取 1 行")
E_END = e0 + H["ngram"]

# F · 参数账本（左下）
f0 = 650
b += head(0, f0, DW, "F", "参数账本")
cw_ = DW * 125 / 176
b.append(rect(0, f0 + 14, cw_, 22, HAIR, WASH, 0.16))
b.append(rect(cw_, f0 + 14, DW - cw_, 22, SIG, SIG, 0.12))
b.append(t(cw_ / 2, f0 + 29, "125B 计算", 8.5, INK, "middle"))
b.append(t(cw_ + (DW - cw_) / 2, f0 + 29, "51B 查表", 8.5, SIG, "middle"))
b.append(rule(0, f0 + 46, DW * 6 / 176, f0 + 46, SIG, 2))
b.append(t(DW * 6 / 176 + 6, f0 + 49, "6B / token 激活", 8, SIG, fam=MONO))

# ---------- 底部资源账
FY = E_END + 18
b.append(rule(0, FY, 720, FY, INK, 1))
b.append(t(0, FY + 18, "KV cache 只写在 12 个 QSA 层：1M 上下文 24.6 GB；48 层全注意力要 ×4 → 98 GB。", 8.5, MUT))
b.append(t(0, FY + 32, "MTP 1 层（混合）用于推测解码；视觉塔 27 层 1152 维，patch 16，2×2 合并后进入同一 embedding。", 8.5, MUT))
H_ = FY + 44

save("qwen4-arch.svg", svg(W_, H_, b, "Qwen4 架构全景：主干、注意力、QSA、MoE、Gated Residual、N-gram Embedding 与参数账本", defs))
