# -*- coding: utf-8 -*-
# 配图（DeepSeek Sparse Attention 一文）：
#   dsa-indexer.svg  lightning indexer 的打分与 top-k 选择（128K 前缀 = 1024 格，选中 16 格）
#   dsa-layer.svg    一层里 DSA 与 MLA 的拼接，以及每位打分开销 / 每 token 缓存的对比条
# 用法：python3 tools/figs/dsa-attn.py
import os
import _kit as K
from _kit import INK, MUT, HAIR, SIG, WASH, SANS, MONO, n, t, rule, rect, box, arw, svg, save

K.OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                     "source", "images", "deepseek-dsa")
os.makedirs(K.OUT, exist_ok=True)

# ==============================================================================
# 图 1：dsa-indexer.svg
# 三行投影（qr / h_t / h_t）→ 逐位打分 → top-k → 128K 前缀点阵（1024 格选 16 格）
# ==============================================================================
b = []
b.append(t(14, 20, "Lightning indexer：给前缀逐位打分，只保留 top-k", 10.5, INK, w="600"))
b.append(t(14, 34, "查询侧复用 MLA 的 q 瓶颈；键侧每个 token 只存一份 128 维 FP8 向量，64 个 indexer 头共用",
           8.5, MUT))

ROWS = [(52, "qr 1536", "wq_b", "q  64 x 128"),
        (94, "h_t 7168", "wk + LayerNorm", "k  128（全头共享）"),
        (136, "h_t 7168", "weights_proj", "w  64")]
for y, src, proj, out in ROWS:
    b.append(t(14, y + 19, src, 9, INK, fam=MONO))
    b.append(arw(80, y + 15, 96, y + 15))
    b.append(box(96, y, 112, 30, proj, 8.5))
    b.append(arw(208, y + 15, 224, y + 15))
    b.append(box(224, y, 122, 30, out, 9))
    b.append(arw(346, y + 15, 372, y + 15))

# 打分框：三行投影汇入
b.append(rect(372, 58, 176, 92, HAIR))
b.append(t(460, 74, "对每个前缀位置 s", 8.5, MUT, "middle"))
frag, w = K.tex(460, 104, r"I_{t,s}=\textstyle\sum_{j} w_{t,j}\,"
                r"\mathrm{ReLU}\!\left(q_{t,j}\cdot k_{s}\right)", 9.5, INK, "middle")
b.append(frag)
b.append(t(460, 132, "ReLU 后按头加权求和，不做 softmax", 8.5, MUT, "middle"))

b.append(arw(460, 150, 460, 166))
b.append(box(398, 166, 124, 26, "top-k = 2048", 9, fam=MONO))
b.append(arw(460, 192, 460, 210))

# 128K 前缀点阵：128 列 x 8 行 = 1024 格，每格 128 token；选中 2048 token = 16 格
PICK = [(0, 7), (1, 23), (1, 88), (2, 41), (2, 112), (3, 15), (3, 64), (3, 105),
        (4, 33), (4, 97), (5, 5), (5, 72), (6, 48), (6, 120), (7, 26), (7, 84)]
defs, body = K.dotfield(78, 214, 128, 8, 4.9, 4.9, 3.9, 3.9, "dsa-prefix", PICK)
b.append(body)
b.append(t(14, 240, "128K", 8.5, INK, fam=MONO))
b.append(t(14, 252, "前缀", 8.5, INK))
b.append(rect(64, 262, 3.9, 3.9, "none", SIG, 1))
b.append(t(78, 268, "1024 格，每格 128 token；选中 16 格 = 2048 token，占 1.6%", 8.5, MUT))
b.append(t(78, 282, "L 不超过 2048 时 top-k 取满，DSA 与稠密注意力相同", 8.5, MUT))

save("dsa-indexer.svg", svg(720, 292, b, "Lightning indexer 打分与 top-k 选择", defs))

# ==============================================================================
# 图 2：dsa-layer.svg
# 左：一层的数据流（indexer 选位置，core attention 只读选中的 latent）
# 右：每位打分开销与每 token 缓存的对比条（按 config 维度算）
# ==============================================================================
b = []
b.append(t(14, 20, "一层里的拼接：indexer 选位置，core attention 只读选中的 latent", 10.5, INK, w="600"))

# 左面板数据流
b.append(box(14, 40, 70, 28, "h_t 7168", 9, fam=MONO))
b.append(arw(84, 54, 100, 54))
b.append(rule(49, 68, 49, 96, MUT))
b.append(arw(49, 96, 100, 96))
b.append(box(100, 40, 108, 28, "indexer（图 1）", 8.5))
b.append(arw(208, 54, 224, 54))
b.append(box(224, 40, 96, 28, "indices ≤ 2048", 8.5, fam=MONO))
b.append(box(100, 82, 108, 28, "MLA 查询 128 头", 8.5))
b.append(arw(208, 96, 224, 96))
b.append(box(224, 82, 96, 28, "q' 512 / q_R 64", 8.5, fam=MONO))

b.append(rule(272, 68, 272, 76, MUT))
b.append(rule(272, 76, 216, 76, MUT))
b.append(arw(216, 76, 216, 132))
b.append(arw(272, 110, 272, 132))

b.append(rect(60, 132, 260, 62, HAIR))
b.append(t(190, 148, "core attention（MQA 模式，只读选中位置）", 9, INK, "middle", "600"))
frag, _ = K.tex(190, 168, r"s_{t,s}=q'_{t}\,c_{s}^{\top}+q^{R}_{t}\,pe_{s}^{\top}", 9, INK, "middle")
b.append(frag)
frag, _ = K.tex(190, 184, r"z_{t}=\textstyle\sum_{s\in S_{t}} P_{t,s}\,c_{s}", 9, INK, "middle")
b.append(frag)
b.append(arw(190, 194, 190, 210))
b.append(box(120, 210, 140, 28, "wkv_b（逐头）+ wo", 8.5))
b.append(arw(190, 238, 190, 252))
b.append(box(160, 252, 60, 26, "u_t", 9, fam=MONO))
b.append(t(60, 292, "indices 以 -inf 掩码加在打分上，softmax 只在选中的 2048 个位置上做", 8.5, MUT))

# 右面板：开销与缓存对比条
XR = 380
b.append(t(XR, 40, "每位（per position）打分开销", 10, INK, w="600"))
b.append(t(XR, 58, "MLA 稠密：128 头 x (576 打分 + 512 聚合) = 139,264 MAC，BF16", 8.5, INK))
b.append(rect(XR, 64, 326, 10, HAIR, WASH, 0.22))
b.append(t(XR, 90, "indexer：64 头 x 128 = 8,192 MAC，FP8", 8.5, INK))
b.append(rect(XR, 96, 19, 10, "none", SIG, 0.4))
b.append(t(XR + 27, 104, "约 1/17，再叠 FP8 的吞吐", 8.5, MUT))

b.append(t(XR, 128, "每 token 每层缓存元素", 10, INK, w="600"))
b.append(t(XR, 146, "MLA：512 latent + 64 位置键 = 576", 8.5, INK))
b.append(rect(XR, 152, 288, 10, HAIR, WASH, 0.22))
b.append(t(XR, 178, "indexer 追加：128 FP8 + 1 scale = 132", 8.5, INK))
b.append(rect(XR, 184, 66, 10, "none", SIG, 0.4))
b.append(t(XR, 210, "DSA 省的是计算，不是显存：缓存反而多约 23%", 8.5, MUT))

b.append(t(XR, 236, "core attention 为 O(L·k)，k = 2048；indexer 仍为 O(L^2)", 9, INK, fam=MONO))
b.append(t(XR, 252, "128K 时只读 1.6% 的位置；按上面的每位开销估算，", 8.5, MUT))
b.append(t(XR, 266, "序列超过约 34K 后 indexer 的总开销会超过 core attention", 8.5, MUT))

save("dsa-layer.svg", svg(720, 300, b, "一层里 DSA 与 MLA 的拼接与开销对比"))
