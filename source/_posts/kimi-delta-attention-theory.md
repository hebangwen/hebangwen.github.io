---
title: Kimi Delta Attention：从 Recurrent 到 Chunkwise 的完整推导
date: 2026-12-17 01:30:00
updated: '2026-12-17 01:30:00'
tags:
  - KDA
  - Linear Attention
  - Transformer
  - CUDA
categories:
  - AI
  - Deep Learning
math: true
---

Kimi Delta Attention（KDA）是 Kimi Linear 提出的线性注意力机制。它继承 Delta Rule 的误差修正能力，并将 Gated DeltaNet 的 Head-wise 遗忘门细化为 Channel-wise 遗忘门。推理时，KDA 可以按 Token 递归更新一个固定大小的状态矩阵；训练和 Prefill 时，则需要把这条递归改写成适合 GPU 的矩阵计算。

本文聚焦 KDA 的数学结构，重点回答一个问题：

> 如何从逐 Token 的 Recurrent 更新，推导出 Chunk 内可并行的矩阵计算？

推导分为四步：

1. 从在线回归得到 KDA 的状态更新式；
2. 展开递归，并用 WY 形式表示状态转移和写入项；
3. 将辅助向量递归整理成 UT 三角线性系统；
4. 推导 Chunkwise 的输出和 Chunk 边界状态更新。

全文统一采用列向量 Key/Query、状态矩阵形状 $d_k\times d_v$ 的约定。这样可以避免不同论文和代码中 $S$、$K$、$V$ 转置方向不一致造成的混淆。

<!-- more -->

## 1. 从 Delta Rule 到 KDA

### 1.1 线性注意力的状态记忆

考虑一个 Key-Value 关联记忆矩阵：

$$
S\in\mathbb{R}^{d_k\times d_v}.
$$

给定 Key $k_t\in\mathbb{R}^{d_k}$，通过 $S^T k_t$ 读取记忆中的 Value：

$$
\hat v_t=S_{t-1}^T k_t.
$$

如果希望当前 Key 对应的输出接近目标 Value $v_t$，可以最小化平方误差：

$$
\mathcal L(S)=\frac12\left\|S^T k_t-v_t\right\|_2^2.
$$

对 $S$ 求梯度：

$$
\nabla_S\mathcal L
=k_t(S^T k_t-v_t)^T.
$$

执行一步梯度下降：

$$
\begin{aligned}
S_t
&=S_{t-1}-\beta_t\nabla_S\mathcal L(S_{t-1})\\
&=S_{t-1}+\beta_t k_t(v_t-S_{t-1}^T k_t)^T.
\end{aligned}
$$

整理得到 Delta Rule：

$$
\boxed{
S_t=(I-\beta_t k_tk_t^T)S_{t-1}
+\beta_t k_tv_t^T
}
\tag{1}
$$

也可以把它理解为三个步骤：

1. 用旧状态预测当前 Value：$\hat v_t=S_{t-1}^T k_t$；
2. 计算预测误差：$e_t=v_t-\hat v_t$；
3. 沿 Key 方向写回误差：$S_t=S_{t-1}+\beta_t k_te_t^T$。

与普通 Linear Attention 的纯外积累加不同，Delta Rule 会先检查当前 Key 已经能从记忆中读出什么，再只写入尚未记住的残差。

### 1.2 从 Head-wise Gate 到 Channel-wise Gate

Delta Rule 能够定向修正记忆，但没有显式的遗忘机制。Gated DeltaNet 在状态更新前加入衰减：

$$
S_t=(I-\beta_t k_tk_t^T)\alpha_t S_{t-1}
+\beta_t k_tv_t^T,
$$

其中 $\alpha_t$ 是标量，一个 Head 内所有 Key 通道共享同一衰减率。

KDA 将标量门扩展为逐 Key 通道的向量门：

$$
\alpha_t\in\mathbb R^{d_k},\qquad
D_t=\operatorname{Diag}(\alpha_t).
$$

于是 KDA 的 Recurrent 更新为：

$$
\boxed{
S_t=(I-\beta_t k_tk_t^T)D_tS_{t-1}
+\beta_t k_tv_t^T
}
\tag{2}
$$

这里的乘法顺序很重要：先通过 $D_t$ 对旧状态的 Key 维度进行衰减，再执行当前 Token 的 Delta 修正。$D_t$ 左乘状态矩阵，因此每个 Key 通道对应状态矩阵的一行。

读取输出为：

$$
\boxed{o_t=S_t^Tq_t.}
\tag{3}
$$

本文把 $\beta_t$ 视为标量写入率；实际模型中它由输入经过相应投影和激活得到。$\alpha_t$ 通常由 log-gate 累积指数化得到，数值实现会使用稳定化技巧。

## 2. 将 Chunk 内递归展开

考虑长度为 $C$ 的一个 Chunk，局部 Token 下标为 $t=1,\ldots,C$。定义单步状态转移矩阵：

$$
A_t=(I-\beta_tk_tk_t^T)D_t.
$$

式（2）可以简写为：

$$
S_t=A_tS_{t-1}+\beta_tk_tv_t^T.
$$

展开前两个 Token：

$$
\begin{aligned}
S_1&=A_1S_0+\beta_1k_1v_1^T,\\
S_2&=A_2A_1S_0
+A_2\beta_1k_1v_1^T
+\beta_2k_2v_2^T.
\end{aligned}
$$

继续展开到 Chunk 末尾：

$$
\boxed{S_t=P_tS_0+H_t}
\tag{4}
$$

其中：

$$
P_t=A_tA_{t-1}\cdots A_1
$$

是旧状态经过 Chunk 前缀更新后的转移矩阵，而：

$$
H_t=\sum_{i=1}^{t}
A_tA_{t-1}\cdots A_{i+1}
\beta_i k_iv_i^T
$$

是 Chunk 内新写入信息的累积。$i=t$ 时，空乘积按单位矩阵处理。

直接计算 $P_t$ 和 $H_t$ 仍然包含矩阵递归。关键在于利用 $D_t$ 是对角矩阵、$k_tk_t^T$ 是 Rank-1 矩阵，把它们表示为“对角项减去若干低秩项”。

### 2.1 累计衰减与相对衰减

定义逐通道累计衰减：

$$
\gamma_t=\alpha_1\odot\alpha_2\odot\cdots\odot\alpha_t
\in\mathbb R^{d_k},
$$

并定义对角矩阵：

$$
G_t=\operatorname{Diag}(\gamma_t)
=D_tD_{t-1}\cdots D_1.
$$

对于 $i\le t$，定义从 Token $i$ 写入之后到 Token $t$ 的相对衰减：

$$
R_{i,t}=D_tD_{t-1}\cdots D_{i+1}
=\operatorname{Diag}(\gamma_t\oslash\gamma_i).
$$

约定 $R_{t,t}=I$。因此，Token $i$ 写入的内容只受到后续 Token $i+1,\ldots,t$ 的 gate 影响，不会被自己的 gate 再衰减一次。

这里的除法和后文的 $K\oslash\Gamma$ 都是逐元素除法。实际实现通常在 log-domain 中处理累计衰减，以避免直接计算很小的 $\gamma_t$ 所带来的下溢问题。

### 2.2 实际实现中的 Log-Gamma：把乘除法变成加减法

前面用 $\alpha_t$ 表示每个 Token、每个 Key 通道的衰减因子，并定义：

$$
\gamma_t=\prod_{j=1}^{t}\alpha_j.
$$

如果直接维护 $\gamma_t$，长序列上会遇到两个问题：

- **数值下溢**：遗忘门通常满足 $0<\alpha_t\le 1$，连续相乘会让 $\gamma_t$ 很快接近浮点数可表示范围的下界；
- **重复乘除成本**：Chunk 内大量使用 $\gamma_t/\gamma_i$，直接构造累计乘积和比值并不划算。

解决办法是把衰减放到 Log Domain。定义自然对数形式：

$$
\ell_t=\ln\alpha_t\le 0.
$$

那么累计衰减满足：

$$
\ln\gamma_t
=\ln\prod_{j=1}^{t}\alpha_j
=\sum_{j=1}^{t}\ell_j.
$$

记 $c_t=\sum_{j=1}^{t}\ell_j$，就有：

$$
\boxed{\gamma_t=\exp(c_t)}
$$

更重要的是，推导中反复出现的相对衰减：

$$
R_{i,t}=\operatorname{Diag}\left(
\frac{\gamma_t}{\gamma_i}
\right)
$$

可以直接改写为：

$$
\boxed{
R_{i,t}
=\operatorname{Diag}\left(
\exp(c_t-c_i)
\right).
}
\tag{17}
$$

也就是说，原本的“累计乘法 + 比值除法”变成“前缀求和 + 差值 + 指数”。实现时不必真的构造 $\gamma_t$，只需要保存 Log 累积量 $c_t$，在需要乘到 Tensor 上时再计算指数。

#### 2.2.1 为什么 Kernel 中经常使用 log2 和 exp2？

GPU Kernel 还可以进一步把自然对数换成以 2 为底的对数。定义：

$$
g_t=\log_2\alpha_t
=\frac{\ln\alpha_t}{\ln 2},
\qquad
\bar c_t=\sum_{j=1}^{t}g_j.
$$

于是：

$$
\boxed{
\gamma_t=2^{\bar c_t},\qquad
\frac{\gamma_t}{\gamma_i}
=2^{\bar c_t-\bar c_i}.
}
\tag{18}
$$

这就对应到 Kernel 中的两个基本操作：

- 对每个 Token 的 Log Gate 做 `cumsum`，得到 $\bar c_t$；
- 用 `exp2` 将累积值或两个累积值之差转换为乘法因子。

例如，Chunk 内 WY 构造需要的相对衰减 Key 为：

$$
k_i^{(\mathrm{end})}
=\left(\frac{\gamma_C}{\gamma_i}\right)\odot k_i
=2^{\bar c_C-\bar c_i}\odot k_i.
$$

对应的逐元素 Kernel 逻辑可以写成：

~~~python
# g_log2: [chunk, key_dim], each element is log2(alpha_t)
g_cumsum = tl.cumsum(g_log2, axis=0)

# Apply cumulative decay to Q.
qg = q * tl.exp2(g_cumsum)

# Express gamma_end / gamma_t without forming gamma explicitly.
g_end = g_cumsum[-1]
kg = k * tl.exp2(g_end[None, :] - g_cumsum)
~~~

这里的代码是数学操作的简化示意，真实实现会按 Tile、Mask 和数据布局加载/存储，并可能融合到同一个 Triton Kernel 中。

#### 2.2.2 对照 FLA KDA 的代码路径

以 [FLA 的 `chunk_fwd.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/chunk_fwd.py) 和 [`chunk_fwd_wy.py`](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/chunk_fwd_wy.py) 为例，可以看到这套转换确实落在实际执行路径中：

1. `chunk_fwd.py` 调用 `chunk_gate_cumsum_fwd`，并传入 `scale=RCP_LN2`。其中 `RCP_LN2 = 1 / \ln 2`，将自然 Log Gate 转成 log2 表示后再做 Chunk-local cumulative sum。
2. 当 Kernel 内融合 Gate 计算时，原始输入先经过 Gate 激活。常见路径为
   $
   \ell_t=-\exp(A_{\log})\,
   \operatorname{softplus}(x_t+\mathrm{dt\_bias}),
   $
   然后乘以 $1/\ln 2$，成为 $g_t=\log_2\alpha_t$。若启用有界 Gate，则对应的 $\ell_t$ 改为有界的负值 Gate，Log Domain 转换步骤相同。
3. `chunk_fwd_wy.py` 中使用 `exp2(b_gk)` 将累计 log2 gate 转成衰减因子；构造 Chunk 末端相对衰减 Key 时，使用
   `exp2(b_gn[None, :] - b_gk)`，这正是式（18）的 $2^{\bar c_C-\bar c_t}$。

注意这里的 `g` / `g_cumsum` 是 **Log Domain 中的 Gate 值**，不是已经指数化的 $\alpha_t$ 或 $\gamma_t$。FLA 的接口文档也将输入 Gate 描述为 log-space；当 `use_gate_in_kernel=False` 时，调用方提供预计算的 Log Gate，Kernel 再执行 Chunk-local 累积。

#### 2.2.3 Chunk-local 累积不等于全序列累计

上面的数学记号 $c_t$ 为了推导方便，写成从序列起点开始的全局累计量。但实际 Chunk Kernel 通常只计算当前 Chunk 内的局部前缀和：

$$
\bar c_t^{(\mathrm{local})}
=\sum_{j=1}^{t}g_j,
\qquad t\in\{1,\ldots,C\}.
$$

这是足够的，因为 WY 中的相对衰减只依赖两个位置的累计量之差：

$$
\bar c_t-\bar c_i
=\sum_{j=i+1}^{t}g_j.
$$

若全局累计量还包含 Chunk 之前的前缀常数 $p$，那么：

$$
(p+\bar c_t^{(\mathrm{local})})
-(p+\bar c_i^{(\mathrm{local})})
=\bar c_t^{(\mathrm{local})}
-\bar c_i^{(\mathrm{local})}.
$$

公共前缀会严格抵消。Chunk 之前的历史影响并没有丢失，而是已经包含在输入状态 $S_{\mathrm{in}}$ 中；当前 Chunk 的累计 Gate 负责 Chunk 内部的相对衰减，以及把输入状态衰减到 Chunk 末尾。

因此，**全局数学累计量用于表达推导，Chunk-local log-cumsum 用于高效实现**。二者在 Chunk 内相对衰减的计算上完全等价。

### 2.3 状态转移的 WY 形式

我们希望将 $P_t$ 表示为：

$$
\boxed{
P_t=G_t-\sum_{i=1}^{t}R_{i,t}k_iw_i^T
}
\tag{5}
$$

其中 $w_i\in\mathbb R^{d_k}$ 是待求的辅助向量。

先看 $t=1$：

$$
P_1=(I-\beta_1k_1k_1^T)D_1
=G_1-k_1(\beta_1G_1k_1)^T.
$$

所以令 $w_1=\beta_1G_1k_1$，式（5）成立。

假设式（5）对 $t-1$ 成立。由递归关系：

$$
P_t=(I-\beta_tk_tk_t^T)D_tP_{t-1}.
$$

代入归纳假设，并利用 $D_tG_{t-1}=G_t$、$D_tR_{i,t-1}=R_{i,t}$：

$$
\begin{aligned}
P_t
={}&(I-\beta_tk_tk_t^T)
\left(G_t-\sum_{i<t}R_{i,t}k_iw_i^T\right)\\
={}&G_t-\sum_{i<t}R_{i,t}k_iw_i^T\\
&-\beta_tk_tk_t^TG_t
+\beta_tk_t\sum_{i<t}
(k_t^TR_{i,t}k_i)w_i^T.
\end{aligned}
$$

将最后两项提取出左侧的 $k_t$，得到：

$$
P_t=G_t-\sum_{i<t}R_{i,t}k_iw_i^T-k_tw_t^T,
$$

只需定义：

$$
\boxed{
w_t=\beta_t\left(
G_tk_t-\sum_{i<t}w_i(k_i^TR_{i,t}k_t)
\right).
}
\tag{6}
$$

于是式（5）对所有 $t$ 成立。这种把一串结构化更新写成低秩修正形式的表达称为 WY representation。

### 2.4 写入项的 WY 形式

对 $H_t$ 做同样的展开。设：

$$
\boxed{
H_t=\sum_{i=1}^{t}R_{i,t}k_iu_i^T
}
\tag{7}
$$

其中 $u_i\in\mathbb R^{d_v}$。

将其代入：

$$
H_t=(I-\beta_tk_tk_t^T)D_tH_{t-1}
+\beta_tk_tv_t^T,
$$

并使用 $D_tR_{i,t-1}=R_{i,t}$，可得：

$$
\begin{aligned}
H_t
={}&\sum_{i<t}R_{i,t}k_iu_i^T
-\beta_tk_t\sum_{i<t}
(k_t^TR_{i,t}k_i)u_i^T\\
&+\beta_tk_tv_t^T.
\end{aligned}
$$

因此令：

$$
\boxed{
u_t=\beta_t\left(
v_t-\sum_{i<t}u_i(k_i^TR_{i,t}k_t)
\right)
}
\tag{8}
$$

即可得到式（7）。

到这里，矩阵状态递归被转换成 $w_t$ 和 $u_t$ 两组向量递归。但它们仍然依赖前面的 Token，尚未获得并行形式。

## 3. UT Transform：把向量递归写成三角线性系统

定义一个严格下三角矩阵 $L\in\mathbb R^{C\times C}$：

$$
L_{t,i}=
\begin{cases}
k_t^TR_{i,t}k_i,&i<t,\\
0,&i\ge t.
\end{cases}
$$

因为 $R_{i,t}$ 是对角矩阵，所以：

$$
k_t^TR_{i,t}k_i=k_i^TR_{i,t}k_t.
$$

将 Chunk 内 Key、Value、辅助向量按行堆叠：

$$
K\in\mathbb R^{C\times d_k},\quad
V,U\in\mathbb R^{C\times d_v},\quad
W\in\mathbb R^{C\times d_k}.
$$

其中 $K$ 的第 $t$ 行是 $k_t^T$，$U$ 的第 $t$ 行是 $u_t^T$，$W$ 的第 $t$ 行是 $w_t^T$。再定义：

$$
B=\operatorname{Diag}(\beta_1,\ldots,\beta_C),
$$

以及 $\Gamma\in\mathbb R^{C\times d_k}$，其第 $t$ 行为 $\gamma_t^T$。

### 3.1 先求 U

式（8）逐行写为：

$$
u_t=\beta_t\left(v_t-\sum_{i<t}L_{t,i}u_i\right).
$$

堆叠后：

$$
U=B(V-LU).
$$

移项：

$$
(I+BL)U=BV.
$$

因此：

$$
\boxed{U=(I+BL)^{-1}BV.}
\tag{9}
$$

这里的逆矩阵不是一般意义上需要稠密求逆的矩阵。$L$ 是严格下三角矩阵，所以 $I+BL$ 是单位下三角矩阵，可以通过 Forward Substitution 求解。

### 3.2 再求 W

式（6）为：

$$
w_t=\beta_t\left(
\gamma_t\odot k_t
-\sum_{i<t}L_{t,i}w_i
\right).
$$

注意 $G_tk_t=\gamma_t\odot k_t$。堆叠后：

$$
W=B((\Gamma\odot K)-LW).
$$

所以：

$$
\boxed{W=(I+BL)^{-1}B(\Gamma\odot K).}
\tag{10}
$$

定义公共变换矩阵：

$$
\boxed{M=(I+BL)^{-1}B,}
$$

便有：

$$
\boxed{
U=MV,\qquad W=M(\Gamma\odot K).
}
\tag{11}
$$

同一个三角变换 $M$ 同时作用于 Value 和衰减后的 Key，这就是 UT transform 的核心结构。

### 3.3 L 如何通过矩阵乘法构造？

根据 $R_{i,t}=\operatorname{Diag}(\gamma_t\oslash\gamma_i)$：

$$
\begin{aligned}
L_{t,i}
&=k_t^T\operatorname{Diag}(\gamma_t\oslash\gamma_i)k_i\\
&=(\gamma_t\odot k_t)^T(k_i\oslash\gamma_i).
\end{aligned}
$$

因此可以将整个矩阵写成：

$$
\boxed{
L=\operatorname{StrictLower}
\left(
(\Gamma\odot K)(K\oslash\Gamma)^T
\right).
}
\tag{12}
$$

这里 $\operatorname{StrictLower}$ 只保留严格下三角部分，对角线和上三角置零。

将它代入 $M$：

$$
\boxed{
M=
\left[
I+
B\operatorname{StrictLower}
\left((\Gamma\odot K)(K\oslash\Gamma)^T\right)
\right]^{-1}B.
}
\tag{13}
$$

这一步把跨 Token 的辅助向量递归转化为矩阵乘法和三角求解。Chunk 内不再需要按 Token 顺序更新完整的 $d_k\times d_v$ 状态矩阵。

## 4. Chunk 边界状态更新

由式（4）：

$$
S_C=P_CS_0+H_C.
$$

将 WY 表示代入：

$$
\begin{aligned}
S_C
={}&G_CS_0
-\sum_{i=1}^{C}R_{i,C}k_iw_i^TS_0\\
&+\sum_{i=1}^{C}R_{i,C}k_iu_i^T.
\end{aligned}
$$

定义 Chunk 末端 Key：

$$
(K_{\mathrm{end}})_i^T
=\left((\gamma_C\oslash\gamma_i)\odot k_i\right)^T,
$$

于是 $K_{\mathrm{end}}\in\mathbb R^{C\times d_k}$。再定义伪 Value（Pseudo-Value）：

$$
\boxed{\widetilde V=U-WS_0.}
\tag{14}
$$

最终得到 Chunk 边界状态更新：

$$
\boxed{
S_{\mathrm{out}}
=G_CS_{\mathrm{in}}
+K_{\mathrm{end}}^T\widetilde V.
}
\tag{15}
$$

这里 $G_C=\operatorname{Diag}(\gamma_C)$。式（15）是一个重要结果：Chunk 内的 $C$ 次状态更新，被压缩成一次对输入状态的逐通道衰减，以及一次矩阵乘法。

需要注意，$\widetilde V$ 并不是模型原始输入的 Value。它扣除了 Chunk 内写入对输入状态 $S_{\mathrm{in}}$ 的依赖，因此也可以理解为相对于 Chunk 初始状态的有效写入量。

## 5. Chunk 内所有 Token 的输出

状态边界更新还不够，训练和 Prefill 需要同时得到 Chunk 中每个 Token 的输出。

由前面的 WY 形式，对任意 $t$：

$$
S_t=G_tS_0+
\sum_{i=1}^{t}R_{i,t}k_i\widetilde v_i^T,
$$

其中 $\widetilde v_i^T$ 是 $\widetilde V$ 的第 $i$ 行。

输出为：

$$
o_t=S_t^Tq_t.
$$

代入：

$$
o_t
=S_0^TG_tq_t
+\sum_{i=1}^{t}
\widetilde v_i(k_i^TR_{i,t}q_t).
$$

利用 $R_{i,t}=\operatorname{Diag}(\gamma_t\oslash\gamma_i)$：

$$
k_i^TR_{i,t}q_t
=(\gamma_t\odot q_t)^T(k_i\oslash\gamma_i).
$$

定义：

$$
Q_\gamma=\Gamma\odot Q,
$$

其中 $Q$ 的第 $t$ 行为 $q_t^T$。将所有 Token 的输出堆叠起来：

$$
\boxed{
O=
Q_\gamma S_{\mathrm{in}}
+
\operatorname{Lower}
\left(
Q_\gamma(K\oslash\Gamma)^T
\right)\widetilde V.
}
\tag{16}
$$

这里 $\operatorname{Lower}$ 保留下三角（包括对角线），因为 Token $t$ 只能读取当前 Chunk 中位置不晚于 $t$ 的写入。

式（16）可以分成两部分：

$$
O_{\mathrm{inter}}=Q_\gamma S_{\mathrm{in}},
$$

表示读取 Chunk 开始之前已经存在的历史记忆；

$$
O_{\mathrm{intra}}=
\operatorname{Lower}
\left(Q_\gamma(K\oslash\Gamma)^T\right)
\widetilde V,
$$

表示读取当前 Chunk 内此前 Token 写入的记忆。

这与普通因果 Attention 的下三角结构很相似，但这里的权重不是 Softmax 相似度，而是经过逐通道衰减和 Delta Rule 修正后的线性关联。

## 6. Recurrent 与 Chunkwise 的对应关系

至此，KDA 的 Chunkwise 计算可以概括为：

| 阶段 | 公式 | 作用 |
| --- | --- | --- |
| Gate 累积 | $\gamma_t=\prod_{j\le t}\alpha_j$ | 得到逐通道累计衰减 |
| 构造依赖矩阵 | $L=\operatorname{StrictLower}((\Gamma\odot K)(K\oslash\Gamma)^T)$ | 编码 Chunk 内 Token 依赖 |
| UT 求解 | $M=(I+BL)^{-1}B$ | 将辅助递归变为三角求解 |
| 辅助变量 | $U=MV,\ W=M(\Gamma\odot K)$ | 得到 WY 系数 |
| 伪 Value | $\widetilde V=U-WS_{\mathrm{in}}$ | 消除对初始状态的重复依赖 |
| 输出 | 式（16） | 计算 Chunk 内所有 Token 输出 |
| 边界状态 | 式（15） | 传递给下一个 Chunk |

整体数据流如下：

~~~mermaid
flowchart TD
    A["Recurrent: S_t = (I - β_t k_t k_tᵀ) D_t S_{t-1} + β_t k_t v_tᵀ"]
    A --> B["累计衰减 Γ 与相对衰减"]
    B --> C["构造严格下三角依赖矩阵 L"]
    C --> D["UT: M = (I + B L)⁻¹ B"]
    D --> E["U = M V；W = M (Γ ⊙ K)"]
    E --> F["Pseudo Value: Ṽ = U - W S_in"]
    F --> G["Chunk Output: O = Qγ S_in + Lower(Qγ (K / Γ)ᵀ) Ṽ"]
    F --> H["Chunk State: S_out = G_C S_in + K_endᵀ Ṽ"]
~~~

Chunk 内的 Token 通过矩阵运算并行处理；Chunk 与 Chunk 之间仍然需要传递 $S_{\mathrm{out}}$。因此 Chunkwise 并没有消除整个序列上的状态依赖，而是把串行依赖的粒度从 Token 缩小到了 Chunk。

## 7. 为什么这种形式适合 GPU？

Recurrent 形式每个 Token 都要更新一个 $d_k\times d_v$ 状态矩阵。它适合单步 Decode：每次只处理一个新 Token，状态固定，不需要保存历史 KV。

但训练和 Prefill 的输入是一段 Token 序列。如果逐 Token 更新状态，Chunk 内大量计算无法充分转化为大规模矩阵乘法。

Chunkwise 形式把主要计算拆成：

- **矩阵乘法**：构造 $L$、计算 $U/W$、计算输出和边界状态；
- **三角求解**：求解单位下三角系统 $(I+BL)X=Y$；
- **跨 Chunk 状态传递**：每个 Chunk 只向下一个 Chunk 传递一个固定大小的 State。

这使实现可以根据硬件特性选择 Chunk Size、矩阵 tile、Warp/CTA 映射和流水策略。Chunk Size 并非纯数学常数：更大的 Chunk 能减少边界状态传递次数，却会增大 $C\times C$ 依赖矩阵和三角求解的开销，也会改变数值稳定性与寄存器/共享内存压力。具体取值应以目标 Kernel 和硬件基准为准，而不是把某个实现的 Chunk Size 当成算法定义。

## 8. Recurrent、Chunkwise 与跨设备并行

单 GPU Chunkwise 解决的是 Chunk 内并行。若进一步把长序列切分到多个设备，还可以利用状态转移的仿射结构。

对一个 Segment，其整体作用可以写成：

$$
f_i(S)=P_iS+H_i.
$$

两个相邻 Segment 的组合为：

$$
\begin{aligned}
f_1(f_0(S))
&=P_1(P_0S+H_0)+H_1\\
&=(P_1P_0)S+(P_1H_0+H_1).
\end{aligned}
$$

因此定义组合运算：

$$
(P_1,H_1)\circ(P_0,H_0)
=(P_1P_0,\ P_1H_0+H_1).
$$

这个运算满足结合律，可以构造 Parallel Prefix Scan，求出每个 Segment 的输入状态。它不是普通的 All-Reduce Sum：合并时既有状态转移矩阵相乘，也有转移矩阵对前序写入项的作用。

这给 KDA 的 Context Parallelism 提供了数学基础。需要区分三个层次：

1. **Recurrent**：逐 Token 更新状态，适合 Decode；
2. **Chunkwise**：Chunk 内矩阵并行，适合 Training/Prefill；
3. **Segment Scan**：跨设备组合仿射状态转移，适合长序列 Context Parallelism。

## 9. 参考资料与代码

- 论文：[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
- 官方实现：[MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear)
- Kernel 实现：[Flash Linear Attention — KDA](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda)
- KDA Chunk 实现：[chunk.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/chunk.py)
- Recurrent 实现：[fused_recurrent.py](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/fused_recurrent.py)

阅读代码时，建议按数学依赖顺序对照：先看 gate 累积与 $L$ 的构造，再看 UT 求解得到 $U/W$，最后看 Pseudo-Value、Chunk Output 和 State Update。不同 Kernel 可能会融合、重排或分块处理这些步骤，变量名也未必与本文完全一致。

## 总结

KDA 的 Chunkwise 推导不是简单地把递归循环“改写成并行循环”，而是利用状态转移矩阵的对角加低秩结构，逐步完成三次变换：

1. **Unroll**：将 Token 递归展开为 $S_t=P_tS_0+H_t$；
2. **WY / UT**：把 $P_t$ 和 $H_t$ 写成低秩形式，并把辅助向量递归转化为下三角线性系统；
3. **Chunkwise**：通过矩阵乘法同时得到 Chunk 内输出和 Chunk 结束状态。

最核心的等式是：

$$
\boxed{
\begin{aligned}
M&=(I+BL)^{-1}B,\\
U&=MV,\\
W&=M(\Gamma\odot K),\\
\widetilde V&=U-WS_{\mathrm{in}}.
\end{aligned}
}
$$

它把原本逐 Token 的状态更新，转化为适合 GPU 执行的矩阵运算，同时保留与 Recurrent 形式一致的因果状态语义。
