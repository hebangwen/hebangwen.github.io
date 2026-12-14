# -*- coding: utf-8 -*-
# OpenCode Go 窗口消耗与等价账（2026-11-02 ~ 11-09 周，切断点 2026-11-08 10:58+08）
# 数据源：run/opencode-go-weekly 数据卡 [D20]/[D16]（切断点口径），金额已按 1 USD = 6.8 CNY 折算
# 画法沿用 tools/figs/_kit.py 的四档色约定：无圆角、无阴影、无渐变，viewBox 1:1 于 720 正文宽
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from _kit import svg, t, rule, rect, box, esc, INK, MUT, HAIR, SIG, SANS, MONO

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "images", "opengo")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 数据（等价金额，人民币；DS 按 UTC 峰谷两段，GLM 单独一档）----
# (日期标签, ds_peak, ds_offpeak, glm)
DAYS = [
    ("11-01", 0.00, 2.31, 0.00),
    ("11-02", 0.00, 3.26, 0.00),
    ("11-03", 1.73, 24.94, 0.00),
    ("11-04", 2.98, 21.77, 0.00),
    ("11-05", 1.98, 11.28, 0.00),
    ("11-06", 0.00, 6.53, 0.00),
    ("11-07", 0.00, 5.03, 6.60),
    ("11-08", 0.34, 0.00, 22.64),   # 半天（至切断点 10:58）；DS 全谷、GLM 为主
]
TOTAL = sum(dp + dof + g for _, dp, dof, g in DAYS)   # ≈ 111.55

W, H = 720, 380
body = []
defs = ""

# ---- 标题与副线 ----
body.append(t(24, 30, "OpenCode Go 本周期窗口消耗与等价账", 15, INK, "start", "600"))
body.append(t(24, 50, "一周（11-01 → 11-08 上午，切断点 10:58）逐日折算 · 1 USD = 6.8 CNY", 9.5, MUT))

# ---- 左：逐日等价账柱状（x 24..410，基线 y=300，顶部 y=92）----
x0, base, top = 24, 300, 92
scale = (base - top) / 28.0   # 最大单日 26.7 ≈ ¥27
pmax = max(dp + dof + g for _, dp, dof, g in DAYS)
scale = (base - top) / pmax
# 基线与刻度线
for gv in (0, 10, 20):
    yy = base - gv * scale
    body.append(rule(x0 - 4, yy, x0 + 386, yy, HAIR, 0.6, dash="2 3", op=0.9))
    body.append(t(x0 - 6, yy + 3, f"¥{gv}", 8, MUT, "end", "400", MONO))
for i, (d, dp, dof, g) in enumerate(DAYS):
    xx = x0 + 10 + i * 47.5
    bw = 30
    ypeak = dp * scale; yoff = dof * scale; yglm = g * scale
    yy = base
    if dof > 0:
        body.append(rect(xx, yy - yoff, bw, yoff, "none", INK, 0.22, 0))
        yy -= yoff
    if dp > 0:
        body.append(rect(xx, yy - ypeak, bw, ypeak, "none", SIG, 0.75, 0))
        yy -= ypeak
    if g > 0:
        body.append(rect(xx, yy - yglm, bw, yglm, "none", MUT, 0.55, 0))
        yy -= yglm
    body.append(t(xx + bw / 2, base + 14, d, 8.5, INK, "middle", "400", MONO))
# 每日合计标注（只标三处高值，避免噪）
for i, (d, dp, dof, g) in enumerate(DAYS):
    tot = dp + dof + g
    if tot >= 10:
        xx = x0 + 10 + i * 47.5 + 15
        body.append(t(xx, base - tot * scale - 5, f"¥{tot:.1f}", 8, INK, "middle", "400", MONO))

# 图例
lx, ly = 252, 66
body.append(rect(lx, ly, 12, 12, "none", INK, 0.22, 0.8))
body.append(t(lx + 16, ly + 10, "DS 谷段", 9, INK))
body.append(rect(lx + 72, ly, 12, 12, "none", SIG, 0.75, 0.8))
body.append(t(lx + 88, ly + 10, "DS 峰段", 9, INK))
body.append(rect(lx + 144, ly, 12, 12, "none", MUT, 0.55, 0.8))
body.append(t(lx + 160, ly + 10, "GLM", 9, INK))

# ---- 右：窗口进度条（x 470..692）----
wx, trw = 470, 214
body.append(t(wx, 92, "配额窗口 · 等价金额刻度（人民币）", 10, INK, "start", "600"))
rows = [
    ("5 小时窗", "¥0 / ¥136", 0.0, "未起扣"),
    ("7 天窗", "已用 ¥122.4 / 满度 ¥340", 0.36, "已用 36%"),
    ("月窗", "¥163.2 / ¥680", 0.24, "已用 24%"),
]
ry = 120
for name, cap, frac, stat in rows:
    body.append(t(wx, ry, name, 9.5, INK))
    body.append(t(wx + trw, ry, stat, 9, SIG if frac > 0 else MUT, "end", "600", MONO))
    body.append(rect(wx, ry + 8, trw, 12, HAIR, "none", 1, 0))
    if frac > 0:
        body.append(rect(wx, ry + 8, trw * frac, 12, "none", SIG, 0.75, 0))
    body.append(t(wx, ry + 34, cap, 8, MUT, "start", "400", MONO))
    ry += 52
# 周窗刻度参考线：¥340（满度）；月窗满度 ¥680 = 每天 ×30 略，直接标在行内
body.append(rule(wx + trw * 0.50, 128, wx + trw * 0.50, 140, MUT, 1, dash="2 2"))

# ---- 底部「资源账」一行 ----
body.append(rule(24, 330, 696, 330, HAIR, 0.8))
body.append(t(24, 350,
    "资源账：本周官方等价 ≈¥112（DS ¥82.2 + GLM ¥29.2）· 月窗外推 ≈¥544 · 相对月费 ¥68 = 8 倍杠杆 · 峰谷全挪谷还可省约 19%",
    9.5, INK))

open(os.path.join(OUT_DIR, "opengo-quota.svg"), "w").write(
    svg(W, H, body, "OpenCode Go 本周期窗口消耗与等价账", defs))
print("saved opengo-quota.svg")
