# -*- coding: utf-8 -*-
# 架构图里的「放大块」：同一份代码既被完整架构图引用，也被章节小图引用，内容不会各画各的。
# 每个函数以标题基线的左端为原点 (0, 0)，W 是可用宽度，返回 (元素列表, defs)。
from _kit import *

# 内容高度（自标题基线向下），章节小图据此定画布高度
H = {"attn": 206, "qsa": 154, "moe": 108, "gr": 172, "ngram": 220}
H_WIDE = {"moe": 88}  # 宽屏（W≥500）下高度不同的块


def at(body, x, y):
    """把一块内容平移到 (x, y)。"""
    return f'<g transform="translate({n(x)},{n(y)})">' + "".join(body) + "</g>"


def attn(W):
    """GDN 与 QSA 并排 + KV cache 增长小图。"""
    b = []
    bw = (W - 8) / 2
    gx, qx = 0, bw + 8
    b.append(rect(gx, 18, bw, 88, HAIR))
    b.append(t(gx + 10, 34, "Gated DeltaNet", 9.5, INK, w="600"))
    b.append(t(gx + 10, 48, "QK 16 · V 48 · head 128", 8, MUT))
    b.append(rect(gx + 10, 60, 36, 36, HAIR, WASH, 0.12))
    b.append(t(gx + 28, 82, "128²", 7.5, MUT, "middle", fam=MONO))
    b.append(t(gx + 54, 74, "state 128 × 128 / head", 8, MUT))
    b.append(t(gx + 54, 88, "113 MB · 与长度无关", 8, MUT))
    b.append(rect(qx, 18, bw, 88, SIG))
    b.append(t(qx + 10, 34, "QSA", 9.5, SIG, w="600"))
    b.append(t(qx + 10, 48, "24 Q / 2 KV · head 256", 8, MUT))
    b.append(t(qx + 10, 62, "budget 2048 token · RoPE 64 / 256", 8, MUT))
    cp = (bw - 20) / 24
    for i in range(24):
        s = i in (3, 11, 18)
        b.append(rect(qx + 10 + i * cp, 72, cp - 2, 8, SIG if s else HAIR, SIG if s else WASH,
                      0.55 if s else 0.10))
    b.append(t(qx + 10, 94, "512 块 · 4 token 一块 · 覆盖 0.2%", 8, MUT))
    # KV 增长：x 是上下文长度 0→1M，y 是 KV cache（线性）
    cx0, cx1, cy0, cy1 = 0, W * 290 / 382, 190, 135
    b.append(t(0, 126, "KV cache 随上下文增长（GB）", 8.5, MUT))
    b.append(rule(cx0, cy0, cx1, cy0, HAIR, 1))
    xn = cx1 * 0.262144
    b.append(rule(xn, cy1 - 2, xn, cy0 + 3, HAIR, 0.8, "3 2"))
    b.append(rule(cx0, cy0, cx1, cy1, MUT, 1, "3 2"))
    b.append(rule(cx0, cy0, cx1, cy0 - (cy0 - cy1) * 24.6 / 98.3, SIG, 1.6))
    b.append(rule(cx0, cy0, cx1, cy0 - (cy0 - cy1) * 0.113 / 98.3, INK, 1.6))
    b.append(t(cx0, 202, "0", 8, MUT, fam=MONO))
    b.append(t(xn, 202, "262K 原生", 8, MUT, "middle", fam=MONO))
    b.append(t(cx1, 202, "1M", 8, MUT, "middle", fam=MONO))
    b.append(t(cx1 + 8, cy1 + 3, "48 层全注意力 98 GB", 8, MUT))
    b.append(t(cx1 + 8, cy0 - (cy0 - cy1) * 24.6 / 98.3 + 3, "QSA 12 层 24.6 GB", 8, SIG))
    b.append(t(cx1 + 8, cy0 + 3, "GDN 36 层 113 MB", 8, INK))
    return b, ""


def qsa(W):
    """块级打分 → top-k → 只对选中的块做注意力（示意 8 块，实际 512 选）。"""
    b = []
    y0 = 14
    bp = 14.4 if W < 500 else 26
    TX = 8 * bp + 37
    sel = {1, 4, 6}
    scores = [0.30, 0.85, 0.22, 0.42, 1.0, 0.26, 0.72, 0.16]
    base = y0 + 92
    kw = bp - 2
    b.append(t(0, y0 + 8, "token", 8, MUT, fam=MONO))
    for i in range(8):
        x, s_ = i * bp, i in sel
        for k in range(4):
            b.append(rect(x + k * kw / 4, y0 + 14, kw / 4 - 0.7, 8, "none", SIG if s_ else HAIR, 1))
        b.append(rule(x, y0 + 26, x + kw, y0 + 26, MUT, 0.8))
        b.append(rect(x, y0 + 30, kw, 8, SIG if s_ else HAIR, SIG if s_ else WASH, 0.5 if s_ else 0.10))
        h = scores[i] * 38
        b.append(rect(x, base - h, kw, h, "none", SIG if s_ else HAIR, 1))
        if s_:
            b.append(arw(x + kw / 2, base + 1, x + kw / 2, base + 10, SIG, None, 1, 2.6))
    b.append(rule(0, base, 8 * bp - 2, base, HAIR, 1))
    b.append(rule(-2, base - 22.8, 8 * bp, base - 22.8, MUT, 0.8, "3 2"))
    b.append(t(0, base - 42, "块级分数", 8, MUT))
    b.append(box(0, base + 10, 8 * bp - 2, 16, "attention（仅选中块）", 8, SIG, color=SIG))
    b.append(t(TX, y0 + 22, "① 每 4 个 token 压成 1 个 micro-block", 8, MUT))
    b.append(t(TX, y0 + 52, "② indexer 给每块打分：4 Q / 1 KV 头，head 128", 8, MUT))
    b.append(t(TX, y0 + 82, "③ 取 top-512 块 = 2048 token，只对它们做注意力", 8, MUT))
    b.append(t(TX, y0 + 104, "1M 上下文：262,144 块里只选 512 → 覆盖 0.2%", 8, SIG))
    b.append(t(TX, y0 + 118, "每层独立压缩，不跨层复用索引", 8, MUT))
    b.append(t(0, y0 + 136, "示意：8 块里选 3 块；实际每次选 512 块", 8, MUT))
    return b, ""


def moe(W):
    """512 个专家点阵，被选中的 10 个 + 共享专家。"""
    b = []
    b.append(box(0, 14, 56, 18, "Router", 7.5))
    b.append(box(68, 14, 56, 18, "shared ×1", 7.5, MUT, color=MUT))
    b.append(t(W, 28, "10 / 512", 9.5, SIG, "end", w="600", fam=MONO))
    b.append(arw(28, 32, 28, 42, MUT, "3 2"))
    picked = {(0, 5), (1, 23), (2, 41), (3, 12), (4, 33), (5, 17), (6, 8), (6, 45), (7, 29), (7, 60)}
    if W < 500:
        cols, rows, ph = 64, 8, 6
    else:  # 宽屏：128 × 4，保持格子接近方形
        cols, rows = 128, 4
        picked = {((r * 64 + c) // cols, (r * 64 + c) % cols) for r, c in picked}
    pw = W / cols
    if W >= 500:
        ph = pw
    defs, f = dotfield(0, 44, cols, rows, pw, ph, pw - 1.8 if W < 500 else pw - 1.5,
                       4.2 if W < 500 else ph - 1.5, "moe", picked)
    b.append(f)
    cap = 104 if W < 500 else 44 + rows * ph + 14
    b.append(t(0, cap, "每 token 取 10 个路由专家 + 1 个共享专家 · 每专家 3 × 2560 × 640 ≈ 4.9M", 8, MUT))
    return b, defs


def gr(W):
    """四条残差分支：读门作用在旧状态，写门作用在层输出。"""
    b = []
    sx = W / 322
    fx = lambda v: v * sx
    lanes = [26 + 16 * i for i in range(4)]
    hy = 110
    RX0 = fx(140)
    RX1 = RX0 + 28
    oxs = [fx(214 + 30 * i) for i in range(4)]
    for i, ly_ in enumerate(lanes):
        heavy = i == 1
        c_, sw_ = (INK, 1.6) if heavy else (MUT, 1)
        b.append(t(0, ly_ + 3, f"b{i+1}", 8, MUT, fam=MONO))
        b.append(rule(18, ly_, RX0, ly_, c_, sw_))
        b.append(rule(RX1, ly_, oxs[i] - 4.5, ly_, c_, sw_))
        b.append(arw(oxs[i] + 4.5, ly_, W, ly_, c_, None, sw_, 3))
        b.append(box(RX0, ly_ - 6, 28, 12, "g_r", 8, SIG, SIG, 0.12, color=SIG, fam=MONO))
        b.append(plus(oxs[i], ly_, 4.5))
        b.append(f'<circle cx="34" cy="{ly_}" r="1.8" fill="{MUT}"/>')
        b.append(rule(oxs[i], hy, oxs[i], 96, MUT))
        b.append(box(oxs[i] - 13, 84, 26, 12, "g_w", 8, SIG, SIG, 0.12, color=SIG, fam=MONO))
        b.append(arw(oxs[i], 84, oxs[i], ly_ + 4.5, MUT, None, 1, 2.6))
    b.append(rule(34, lanes[0], 34, hy, MUT))
    b.append(arw(34, hy, 50, hy))
    b.append(box(50, hy - 10, 70, 20, "Layer(h)", 8.5))
    b.append(rule(120, hy, oxs[-1], hy, MUT))
    b.append(tex(0, 136, r"\mathbf{x}_b' = g^{\mathrm{r}}_b\odot\mathbf{x}_b + g^{\mathrm{w}}_b\odot\mathrm{Layer}(\mathbf{h})", 11)[0])
    b.append(t(0, 154, "hc_count 4 · 低秩门 320 · 去掉分支间的混合矩阵 B", 8, MUT))
    b.append(t(0, 168, "残差状态可存 FP8，访存减半；加粗一条示意自发形成的远程通路", 8, MUT))
    return b, ""


def ngram(W):
    """三元组 → 混合哈希 → 16 张子表各取 1 行 → 并入第 3 层；下方是存储体积。"""
    b = []
    y0 = 14
    for i, nm in enumerate(("t−2", "t−1", "t")):
        x = i * 68
        b.append(box(x, y0, 56, 16, nm, 8, HAIR, fam=MONO))
        b.append(arw(x + 28, y0 + 16, x + 28, y0 + 30))
    b.append(t(206, y0 + 12, "ngram_size = 3", 8, MUT, fam=MONO))
    b.append(rect(0, y0 + 30, 244, 28, SIG))
    b.append(tex(122, y0 + 48, r"h=\bigoplus_{i=0}^{n-1} x_{t-i}\,m_i \bmod 2^{64},\ \mathrm{row}=h \bmod p_h", 10, INK, "middle")[0])
    b.append(t(256, y0 + 47, "地址只依赖上下文，可预取", 8, MUT))
    tp = (W - 2) / 8
    tw = tp - 6.5
    for r_, (nm, ty0) in enumerate((("bigram × 8", y0 + 80), ("trigram × 8", y0 + 114))):
        b.append(t(0, ty0 - 4, nm, 8, MUT))
        for i in range(8):
            x = i * tp
            b.append(rect(x, ty0, tw, 20, HAIR, WASH, 0.10))
            b.append(rect(x, ty0 + ((i * 3 + r_ * 5 + 1) % 8) * 2.2 + 1, tw, 2.4, "none", SIG, 1))
    b.append(arw(96, y0 + 58, 96, y0 + 70, MUT, "3 2"))
    b.append(t(0, y0 + 152, "每 token 取 16 行 × 2560 维 → 并入第 3 层的 hidden（ple_layer_ids = [2]）", 8.5, MUT))
    for i, (nm, gb) in enumerate((("bf16", 102), ("INT8", 51), ("IQ4_NL", 26))):
        by = y0 + 164 + i * 14
        w = 240 * gb / 102 * (W / 382)
        b.append(rect(0, by, w, 8, SIG, SIG, 0.18))
        b.append(t(w + 8, by + 8, f"{nm}  {gb} GB", 8, SIG, fam=MONO))
    return b, ""
