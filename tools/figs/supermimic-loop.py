# -*- coding: utf-8 -*-
# SuperMimic 训练闭环：采集 → 拟合世界模型 → 改进策略，梯度只走学到的模型。
# 复用 qwen4 的 _kit 原语，输出到 source/images/supermimic/。
import os
import _kit as K

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "..", "source", "images", "supermimic")

W, H = 720, 412
PT, PB = 30, 310          # 面板上下
BT, BH = 340, 34          # 回放缓冲区


def texm(x, y, src, size=8, fill=K.INK, anchor="middle"):
    s, w = K.tex(x, y, src, size, fill, anchor)
    return s


def panel(x, w, label):
    return (K.rect(x, PT, w, PB - PT, K.HAIR)
            + K.t(x + 10, PT + 16, label, 11, K.INK, "start", "600"))


def trained(x, y, w, h, label_src, size=10):
    s, tw = K.tex(x + w / 2, y + h / 2 + size * 0.32, label_src, size, K.SIG, "middle")
    return K.rect(x, y, w, h, K.SIG, K.SIG, 0.10) + s


def frozen(x, y, w, h, label_src, size=10):
    s, tw = K.tex(x + w / 2, y + h / 2 + size * 0.32, label_src, size, K.INK, "middle")
    return K.rect(x, y, w, h, K.HAIR) + s


b = []

# ---- 顶部：下一轮迭代 -------------------------------------------------
p1, p2, p3 = 10, 247, 484
PW = 226
c1, c2, c3 = p1 + PW / 2, p2 + PW / 2, p3 + PW / 2
b.append(K.rule(c3, PT, c3, 16, K.MUT))
b.append(K.rule(c3, 16, c1, 16, K.MUT))
b.append(K.arw(c1, 16, c1, PT, K.MUT))
b.append(K.t(360, 12, "下一轮迭代", 8.5, K.MUT, "middle"))

# ---- ① 采集数据 -------------------------------------------------------
b.append(panel(p1, PW, "① 采集数据"))
py, sy, sh = 70, 180, 32
b.append(frozen(p1 + 38, py, 86, sh, r"\pi_\theta", 10))
b.append(frozen(p1 + 38, sy, 86, sh, r"\text{仿真器}", 9))
b.append(K.t(p1 + 38 + 43, sy + sh + 11, "MuJoCo Warp", 7.5, K.MUT, "middle", fam=K.MONO))
b.append(K.arw(p1 + 16, py + sh / 2, p1 + 38, py + sh / 2))
b.append(texm(p1 + 27, py + sh / 2 - 6, r"g_t", 7.5))
b.append(K.arw(p1 + 81, py + sh, p1 + 81, sy))
b.append(texm(p1 + 85, (py + sh + sy) / 2 + 3, r"a_t{+}\epsilon_t", 7.5, K.INK, "start"))
b.append(K.rule(p1 + 134, sy + sh / 2, p1 + 148, sy + sh / 2, K.MUT))
b.append(K.rule(p1 + 148, sy + sh / 2, p1 + 148, py + sh / 2, K.MUT))
b.append(K.arw(p1 + 148, py + sh / 2, p1 + 134, py + sh / 2, K.MUT))
b.append(texm(p1 + 152, (py + sh + sy) / 2 + 3, r"o_{t+1}", 7.5, K.INK, "start"))
b.append(K.arw(p1 + 81, sy + sh, p1 + 81, BT))
b.append(texm(p1 + 85, 268, r"(s_t,\ a_t{+}\epsilon_t,\ \xi)", 7.5, K.INK, "start"))
b.append(K.t(p1 + 85, 286, "动作噪声只为拓宽模型的训练分布", 7.5, K.MUT, "start"))

# ---- ② 拟合世界模型 ---------------------------------------------------
b.append(panel(p2, PW, "② 拟合世界模型"))
mx, mw, mh = c2 - 45, 90, 32
my = 120
b.append(texm(c2, 66, r"\mathcal{L}_{\mathrm{WM}}", 9))
b.append(K.arw(mx + mw / 2, my, mx + mw / 2, 74))
b.append(texm(c2 - 5, 100, r"\hat{s}_j", 7.5, K.INK, "end"))
b.append(K.arw(mx + mw / 2 + 22, 74, mx + mw / 2 + 22, my, K.MUT, "3 3"))
b.append(texm(c2 + 27, 100, r"\nabla_\omega", 7.5, K.SIG, "start"))
b.append(trained(mx, my, mw, mh, r"f_\omega", 10))
b.append(K.t(c2 - 4, my + mh + 12, "动力学 + 奖励 / 观测 / 终止四个头", 7.5, K.MUT, "end"))
b.append(K.arw(c2, BT, c2, my + mh))
b.append(texm(c2 + 4, 244, r"(s_0,\ a_{0:k-1},\ \xi)", 7.5, K.INK, "start"))
b.append(K.t(c2 + 4, 292, "k = 8 步自回归窗口", 7.5, K.MUT, "start"))

# ---- ③ 改进策略 -------------------------------------------------------
b.append(panel(p3, PW, "③ 改进策略"))
nx, nw = c3 + 20, 90          # π / f_ω 右列
jx, jw, jh = p3 + 12, 52, 30  # 左列：J 与评论家
jy, vy = 151, 236
b.append(K.arw(nx + nw - 18, 36, nx + nw - 18, 56))
b.append(texm(nx + nw - 14, 48, r"g_t", 7.5, K.INK, "start"))
b.append(trained(nx, 56, nw, 32, r"\pi_\theta", 10))
fy = 150
b.append(frozen(nx, fy, nw, 32, r"f_\omega", 10))
xr = nx + nw + 12
b.append(K.rule(xr, fy + 16, xr, 72, K.MUT))
b.append(K.rule(nx + nw, fy + 16, xr, fy + 16, K.MUT))
b.append(K.arw(xr, 72, nx + nw, 72, K.MUT))
b.append(texm(xr - 4, 120, r"\hat{\bar{o}}_t{+}\eta_t", 7.5, K.INK, "end"))
b.append(K.arw(nx + nw / 2, 88, nx + nw / 2, fy))                       # a_t 向下
b.append(texm(nx + nw / 2 + 4, 122, r"a_t", 7.5, K.INK, "start"))
b.append(K.rule(nx + 26, fy, nx + 26, 88, K.MUT, 1, "3 3"))             # ∇θ 向上
b.append(K.arw(nx + 26, 92, nx + 26, 88, K.MUT, "3 3"))
b.append(texm(nx + 22, 122, r"\nabla_\theta", 7.5, K.SIG, "end"))
b.append(frozen(jx, jy, jw, jh, r"\hat{J}(\theta)", 9))
b.append(K.arw(nx, fy + 10, jx + jw, fy + 10))                          # r̂ → J
b.append(texm((nx + jx + jw) / 2, fy + 4, r"\hat{r}_{t+1}", 7))
b.append(K.arw(jx + jw, fy + 24, nx, fy + 24, K.MUT, "3 3"))            # J → 梯度
b.append(K.arw(nx, fy + 28, jx + jw, vy + 15))                          # ŝ_H → V
b.append(texm(nx - 14, 208, r"\hat{s}_H", 7.5, K.INK, "middle"))
b.append(trained(jx, vy, jw, jh, r"V_\psi", 9))
b.append(K.t(jx + jw / 2, vy + jh + 11, "引导 H 步之外的回报", 7.5, K.MUT, "middle"))
b.append(K.arw(nx + nw / 2, BT, nx + nw / 2, fy + 32))
b.append(texm(nx + nw / 2 + 4, 312, r"(s_0,\ \xi)", 7.5, K.INK, "start"))
b.append(K.t(nx + nw / 2 - 4, 300, "H = 32 步想象 rollout", 7.5, K.MUT, "end"))

# ---- 回放缓冲区 -------------------------------------------------------
b.append(K.rect(p1, BT, 700, BH, K.HAIR))
b.append(K.t(360, BT + BH / 2 + 4, "回放缓冲区 B", 9.5, K.INK, "middle", "600"))
b.append(K.t(700, BT + BH / 2 + 4, "定长 · 新替旧", 8, K.MUT, "end", fam=K.MONO))

# ---- 图例 -------------------------------------------------------------
ly = 396
b.append(K.rule(p1, ly, p1 + 26, ly, K.MUT))
b.append(K.t(p1 + 32, ly + 3, "数据流", 8, K.MUT))
b.append(K.rule(p1 + 90, ly, p1 + 116, ly, K.MUT, 1, "3 3"))
b.append(K.t(p1 + 122, ly + 3, "梯度（只走学习到的世界模型）", 8, K.MUT))
b.append(K.rect(p1 + 300, ly - 8, 22, 14, K.SIG, K.SIG, 0.10))
b.append(K.t(p1 + 328, ly + 3, "这一阶段被训练的模块", 8, K.MUT))

b.append(K.svg(W, H, b, "SuperMimic 训练闭环：采集数据、拟合世界模型、通过世界模型改进策略"))

os.makedirs(OUT, exist_ok=True)
p = os.path.join(OUT, "supermimic-loop.svg")
open(p, "w").write(b[-1])
print("ok", os.path.abspath(p), len(b[-1].encode()), "bytes")
