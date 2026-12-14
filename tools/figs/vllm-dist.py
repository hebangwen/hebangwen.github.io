# -*- coding: utf-8 -*-
# 配图（vLLM 单机 8 卡并行实测一文）：
#   mem-layout.svg     单卡 140 GiB 显存切分（0.90 预算 = 126.36 GiB）与服务级 KV 池总容量
#   bench-scaling.svg  四种并行布局在 C = 1 / 16 / 64 / 128 下的输出吞吐与 TTFT/TPOT p50
# 用法：python3 tools/figs/vllm-dist.py
import os
import _kit as K
from _kit import INK, MUT, HAIR, SIG, WASH, SANS, MONO, n, t, rule, rect, svg, save

K.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                     "source", "images", "vllm-dist")
os.makedirs(K.OUT, exist_ok=True)

# ==============================================================================
# 图 1：mem-layout.svg
# 左列：单卡 126.36 GiB 预算切分（权重 + 激活/Graph + 可用 KV），1 GiB = 2.4 px
# 右列：服务级 KV 池总容量（2,823,248 tokens 满刻度 = 204 px），按池切分
# ==============================================================================
b = []
X0 = 14
W_BAR = 304     # 126.36 GiB -> 304 px
SC_GIB = W_BAR / 126.36
RX0 = 362       # 右列起点
W_POOL = 200    # 右列最大池宽（对应 2,823,248 tokens）
SC_TOK = W_POOL / 2823248.0

b.append(t(X0, 20, "单卡显存切分（0.90 × 140.4 = 126.36 GiB 预算）", 10, INK, w="600"))
b.append(t(RX0, 20, "服务级 KV 池总容量与满长并发（8,192 tok/req）", 10, INK, w="600"))

# 顶部刻度（左：0 / 32 / 64 / 96 / 126.4 GiB）
for gv in (0, 32, 64, 96, 126.36):
    gx = X0 + gv * SC_GIB
    b.append(rule(gx, 32, gx, 37, MUT, 0.8))
    lbl = f"{gv:.0f}" if gv < 120 else "126.4 GiB"
    anc = "start" if gv == 0 else ("end" if gv > 120 else "middle")
    b.append(t(gx, 30, lbl, 7.5, MUT, anc, fam=MONO))

# Rows: (label, sub, weight_gib, act_gib, kv_gib, act_note, kv_kib_tok, pools, total_tok_str, conc_str)
ROWS = [
    ("TP8",      "80 层 × 1 KV 头", 16.46, 3.43, 106.47, "激活 3.43 GiB", "40.12",
     [2782640], "2,782,640", "339.68x"),
    ("TP4×PP2",  "40 层 × 2 KV 头", 16.46, 1.43, 108.47, "激活 1.43 GiB", "40.29",
     [2823248], "2,823,248", "344.63x"),
    ("TP4×DP2",  "80 层 × 2 KV 头", 32.89, 1.97, 91.50,  "激活 1.97 GiB", "80.00",
     [1199280, 1199280], "2,398,560", "146.40x × 2 = 292.80x"),
    ("TP2×DP4",  "80 层 × 4 KV 头", 65.74, 2.38, 58.24,  "其余 60.62 GiB（4 池 KV）", "≈160",
     [381664, 381664, 383344, 383296], "1,529,968", "46.59x×2 + 46.79x×2"),
]

Y_START = 48
ROW_H = 52
BAR_H = 18

for idx, (name, sub, wg, ag, kg, act_note, kib, pools, tot_s, conc_s) in enumerate(ROWS):
    y = Y_START + idx * ROW_H
    # 左列标题行：左侧布局名 + 结构，右侧靠齐标激活开销，互不重叠
    b.append(t(X0, y + 10, name, 9.5, INK, w="600", fam=MONO))
    b.append(t(X0 + 58, y + 10, sub, 8, MUT))
    b.append(t(X0 + W_BAR, y + 10, act_note, 8, SIG if idx < 3 else MUT, "end",
               "600" if idx == 0 else "400", fam=MONO))

    by = y + 16
    ww = wg * SC_GIB
    aw = ag * SC_GIB
    kw = kg * SC_GIB
    # 权重段：中灰填充
    b.append(rect(X0, by, ww, BAR_H, HAIR, INK, 0.28, 0.8))
    if idx < 3:
        # 激活/开销段：强调色填充（突出 TP8 3.43 GiB 激活开销）
        b.append(rect(X0 + ww, by, aw, BAR_H, SIG, SIG, 0.72, 0.8))
        # 可用 KV 段：浅底细框
        b.append(rect(X0 + ww + aw, by, kw, BAR_H, HAIR, WASH, 0.10, 0.8))
        b.append(t(X0 + ww / 2, by + 12.5, f"{wg:.2f}", 8, INK, "middle", fam=MONO))
        b.append(t(X0 + ww + aw + kw / 2, by + 12.5, f"KV {kg:.2f} GiB", 8, INK, "middle", fam=MONO))
    else:
        # TP2×DP4 仅记录了权重 65.74 GiB 与 KV 总 token 数
        b.append(rect(X0 + ww, by, aw + kw, BAR_H, HAIR, WASH, 0.10, 0.8, dash="3 2"))
        b.append(t(X0 + ww / 2, by + 12.5, f"权重 {wg:.2f} GiB", 8, INK, "middle", fam=MONO))
        b.append(t(X0 + ww + (aw + kw) / 2, by + 12.5, "KV + 激活", 8, MUT, "middle"))

    # 右列：按池切分画总 KV Token
    b.append(t(RX0, y + 10, f"每卡 {kib} KiB/tok · {len(pools)} 个独立 KV 池", 8, MUT))
    px = RX0
    gap = 3 if len(pools) > 1 else 0
    total_w = sum(p * SC_TOK for p in pools)
    for p_tok in pools:
        pw = (p_tok / sum(pools)) * (total_w - gap * (len(pools) - 1))
        b.append(rect(px, by, pw, BAR_H, SIG if len(pools) == 1 else HAIR,
                      SIG if len(pools) == 1 else INK, 0.18 if len(pools) == 1 else 0.16, 0.8))
        px += pw + gap
    # 右侧总计数字
    tx = RX0 + total_w + 8
    b.append(t(tx, by + 8.5, f"{tot_s} tok", 8.5, INK, "start", "500", fam=MONO))
    b.append(t(tx, by + 18, conc_s, 7.5, MUT, "start", fam=MONO))

# 图例与底部资源账
LY = Y_START + 4 * ROW_H + 8
b.append(rect(X0, LY - 8, 12, 9, HAIR, INK, 0.28, 0.8))
b.append(t(X0 + 16, LY, "每卡模型权重", 8, MUT))
b.append(rect(X0 + 96, LY - 8, 12, 9, SIG, SIG, 0.72, 0.8))
b.append(t(X0 + 112, LY, "激活与运行时开销（TP8 达 3.43 GiB，TP4×PP2 仅 1.43 GiB）", 8, MUT))
b.append(rect(X0 + 388, LY - 8, 12, 9, HAIR, WASH, 0.10, 0.8))
b.append(t(X0 + 404, LY, "单卡可用 KV 显存", 8, MUT))

b.append(rule(X0, LY + 12, 706, LY + 12, HAIR, 0.8))
b.append(t(X0, LY + 27,
           "资源账：DP2 每卡多放 16.43 GiB 权重，总 KV 池比 TP8 少 13.8%；DP4 每卡权重 65.74 GiB，总 KV 池降至 TP8 的 55.0%，切成 4 个小池。",
           8, INK))

save("mem-layout.svg", svg(720, LY + 38, b,
                           "单卡显存切分与服务级 KV 池总容量：对比 TP8、TP4×PP2、TP4×DP2、TP2×DP4"))


# ==============================================================================
# 图 2：bench-scaling.svg
# 三栏并排（C = 1 / 16 / 64 / 128）：
#   左栏：输出吞吐 out tok/s（含 C=128 时 TP4×DP2 757 超越 TP8 727）
#   中栏：TTFT p50 (s)（含 C=16/64 DP2 显著低于 TP8，C=128 波次同步反超至 6.61s vs 3.50s）
#   右栏：TPOT p50 (ms)（含 C=1 TP8 8.9ms 最快，C≥64 跨过拐点 ~37 后 TP8/DP2/DP4 收敛）
# ==============================================================================
b = []

# 面板几何：下移 P_TOP，让顶部图例与三栏小标题完全分开
P_TOP = 68
P_BOT = 248
P_H = P_BOT - P_TOP     # 180 px
P1_X, P2_X, P3_X = 36, 276, 514
PW = 166                # 右侧留出 26 px 给 C=128 的终点数字标注

b.append(t(14, 20, "四种布局在 1 / 16 / 64 / 128 并发下的吞吐与延迟实测（输入 2048 · 输出 256 · BF16）", 10, INK, w="600"))

# 顶部图例（y = 36）
legs = [
    ("TP8（单池 8 卡）",       INK, "none", "600"),
    ("TP4×DP2（双实例×4 卡）", SIG, "none", "600"),
    ("TP2×DP4（四实例×2 卡）", INK, "4 2",  "400"),
    ("TP4×PP2（2 段流水线）",  MUT, "2 2",  "400"),
]
lx = 14
for name, col, dsh, wt in legs:
    b.append(rule(lx, 36, lx + 22, 36, col, 1.5, dash=None if dsh == "none" else dsh))
    b.append(rect(lx + 8.5, 33.5, 5, 5, col, col, 1 if col == SIG else 0.22, 1))
    b.append(t(lx + 27, 39, name, 8, col if col == SIG else INK, w=wt))
    lx += 168

CONCS = [1, 16, 64, 128]
X_OFF = [10, 58, 106, 154]   # 面板内 4 个并发档位的横坐标偏移

# 数据表
THRU = {
    "TP8":     [99,  544, 703, 727],
    "TP4×DP2": [63,  486, 709, 757],
    "TP2×DP4": [37,  359, 643, 730],
    "TP4×PP2": [63,  312, 380, 386],
}
TTFT50 = {
    "TP8":     [323,  2951, 4633, 3499],
    "TP4×DP2": [586,  1174, 2854, 6613],
    "TP2×DP4": [1089, 1159, 1432, 9701],
    "TP4×PP2": [585,  3344, 6649, 6682],
}
TPOT50 = {
    "TP8":     [8.9,  18.1, 72.7,  161.8],
    "TP4×DP2": [13.5, 26.3, 71.4,  144.8],
    "TP2×DP4": [23.2, 36.4, 84.2,  134.2],
    "TP4×PP2": [13.7, 38.2, 140.6, 304.5],
}

STYLE = {
    "TP8":     (INK, None,  1.3),
    "TP4×DP2": (SIG, None,  1.6),
    "TP2×DP4": (INK, "4 2", 1.1),
    "TP4×PP2": (MUT, "2 2", 1.1),
}


def draw_panel(px, title, unit, ymax, ticks, data):
    out = []
    out.append(t(px, P_TOP - 10, title, 9, INK, w="600"))
    out.append(t(px + PW, P_TOP - 10, unit, 7.5, MUT, "end", fam=MONO))
    # 水平网格线与纵轴刻度
    for tv in ticks:
        yy = P_BOT - (tv / ymax) * P_H
        out.append(rule(px, yy, px + PW, yy, HAIR, 0.6, dash="2 2" if tv > 0 else None))
        lbl = f"{tv/1000:.0f}s" if unit == "秒 (s)" and tv >= 1000 else (f"{tv}" if tv > 0 else "0")
        out.append(t(px - 5, yy + 3, lbl, 7.5, MUT, "end", fam=MONO))
    # 横轴并发刻度
    for xi, c in zip(X_OFF, CONCS):
        xx = px + xi
        out.append(rule(xx, P_BOT, xx, P_BOT + 4, MUT, 0.8))
        out.append(t(xx, P_BOT + 14, f"C={c}", 7.5, INK, "middle", fam=MONO))
    # 折线与数据点
    for name in ("TP4×PP2", "TP2×DP4", "TP8", "TP4×DP2"):
        col, dsh, sw = STYLE[name]
        vals = data[name]
        pts = [(px + xi, P_BOT - (v / ymax) * P_H) for xi, v in zip(X_OFF, vals)]
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            out.append(rule(x1, y1, x2, y2, col, sw, dash=dsh))
        for x, y in pts:
            is_sig = (name == "TP4×DP2")
            out.append(rect(x - 2.3, y - 2.3, 4.6, 4.6, col, col, 1 if is_sig else 0.22, 1))
    return out


# 左栏：输出吞吐 (ymax = 800)
b += draw_panel(P1_X, "① 输出吞吐 out tok/s", "tok/s", 800, [0, 200, 400, 600, 800], THRU)
b.append(t(P1_X + X_OFF[0], P_BOT - (99/800)*P_H - 7, "99", 7.5, INK, "middle", fam=MONO))
b.append(t(P1_X + X_OFF[0] + 6, P_BOT - (63/800)*P_H + 2, "63", 7.5, MUT, "start", fam=MONO))
b.append(t(P1_X + X_OFF[1] - 5, P_BOT - (544/800)*P_H - 4, "544", 7.5, INK, "end", fam=MONO))
b.append(t(P1_X + X_OFF[1] + 5, P_BOT - (486/800)*P_H + 8, "486", 7.5, SIG, "start", fam=MONO))
b.append(t(P1_X + X_OFF[3] + 6, P_BOT - (757/800)*P_H - 1, "757", 7.5, SIG, "start", "600", fam=MONO))
b.append(t(P1_X + X_OFF[3] + 6, P_BOT - (727/800)*P_H + 8, "727", 7.5, INK, "start", fam=MONO))
b.append(t(P1_X + X_OFF[3] + 6, P_BOT - (386/800)*P_H + 3, "386", 7.5, MUT, "start", fam=MONO))

# 中栏：TTFT p50 (ymax = 10000 ms)
b += draw_panel(P2_X, "② 首 Token 延迟 TTFT p50", "秒 (s)", 10000, [0, 2000, 4000, 6000, 8000, 10000], TTFT50)
b.append(t(P2_X + X_OFF[1] + 5, P_BOT - (2951/10000)*P_H + 7, "2.95s", 7, INK, "start", fam=MONO))
b.append(t(P2_X + X_OFF[1] + 5, P_BOT - (1174/10000)*P_H + 9, "1.17s", 7, SIG, "start", "600", fam=MONO))
b.append(t(P2_X + X_OFF[2] - 5, P_BOT - (4633/10000)*P_H - 4, "4.63s", 7, INK, "end", fam=MONO))
b.append(t(P2_X + X_OFF[2] - 5, P_BOT - (2854/10000)*P_H - 3, "2.85s", 7, SIG, "end", "600", fam=MONO))
b.append(t(P2_X + X_OFF[2] + 5, P_BOT - (1432/10000)*P_H + 8, "1.43s", 7, INK, "start", fam=MONO))
b.append(t(P2_X + X_OFF[3] + 6, P_BOT - (9701/10000)*P_H + 3, "9.70s", 7, INK, "start", fam=MONO))
b.append(t(P2_X + X_OFF[3] + 6, P_BOT - (6613/10000)*P_H + 4, "6.61s", 7.5, SIG, "start", "600", fam=MONO))
b.append(t(P2_X + X_OFF[3] + 6, P_BOT - (3499/10000)*P_H + 3, "3.50s", 7.5, INK, "start", "600", fam=MONO))

# 右栏：TPOT p50 (ymax = 320 ms)
b += draw_panel(P3_X, "③ 每 Token 延迟 TPOT p50", "ms", 320, [0, 80, 160, 240, 320], TPOT50)
b.append(t(P3_X + X_OFF[0] + 5, P_BOT - (8.9/320)*P_H + 8, "8.9", 7, INK, "start", fam=MONO))
b.append(t(P3_X + X_OFF[0] + 5, P_BOT - (23.2/320)*P_H - 5, "23.2", 7, MUT, "start", fam=MONO))
b.append(t(P3_X + X_OFF[3] + 6, P_BOT - (304.5/320)*P_H + 3, "304.5", 7.5, MUT, "start", fam=MONO))
b.append(t(P3_X + X_OFF[3] + 6, P_BOT - (161.8/320)*P_H - 4, "161.8", 7, INK, "start", fam=MONO))
b.append(t(P3_X + X_OFF[3] + 6, P_BOT - (144.8/320)*P_H + 4, "144.8", 7, SIG, "start", "600", fam=MONO))
b.append(t(P3_X + X_OFF[3] + 6, P_BOT - (134.2/320)*P_H + 12, "134.2", 7, INK, "start", fam=MONO))

# 底部三栏关键现象说明
BY = 280
b.append(rule(14, BY - 8, 706, BY - 8, HAIR, 0.8))
b.append(t(14, BY + 5,
           "① C≥64 跨过算力拐点（batch≈37），TP4×DP2 靠更少 AllReduce 与双引擎 16K token 预算反超 TP8（757 vs 727 tok/s）；TP4×PP2 因权重重读停在 386。",
           7.8, INK))
b.append(t(14, BY + 19,
           "② C=16/64 混合批次下 DP2 单步吞吐 2×8K token，TTFT p50 显著低于 TP8；C=128 打满并发上限触发波次同步，TP8 3.50s 反超 DP2 6.61s。",
           7.8, INK))

save("bench-scaling.svg", svg(720, BY + 28, b,
                              "四种并行布局在 C=1/16/64/128 下的输出吞吐、TTFT p50 与 TPOT p50 曲线"))
