---
title: DeepSeek-V3 的 MLA：从 40,960 到 576，KV Cache 如何被压缩
date: 2026-11-30 21:30:00
updated: '2026-12-15 19:30:00'
tags:
  - DeepSeek
  - LLM
  - Attention
  - KV Cache
categories:
  - AI
  - Deep Learning
math: true
---

DeepSeek-V3 有 128 个注意力头，但解码时，每层每个 token 的 KV cache 不必保存 128 份展开后的 K/V。MLA（Multi-Head Latent Attention）把它们压缩成一份 **512 维 latent** 和一份 **64 维 RoPE key**，总共 **576 个数**。如果按逐头展开的方式缓存，则需要 40,960 个数。

这不是简单地把 K/V 降维：MLA 利用矩阵乘法的结合律，把原本发生在历史 token 上的 K、V 投影分别移动到 query 一侧和注意力聚合之后。这样，历史缓存始终保持压缩形态，只有当前 token 的计算和最终输出需要经过相应投影。

本文从 KV Cache 的存储问题出发，拆解 MLA 的数据流、Absorb 变换、解码过程与实际成本，并比较 MHA、MQA、GQA 和 MLA 的缓存容量。

<!-- more -->

- 论文：[DeepSeek-V2：A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- 技术报告：[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- 官方实现：[DeepSeek-V3 inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- 官方配置：[DeepSeek-V3 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)
- 后续阅读：[DeepSeek Sparse Attention：从 Indexer 到稀疏 Attention Kernel](/2026/12/02/deepseek-sparse-attention/)

---

## 为什么需要 MLA：KV Cache 才是长上下文解码的存储压力

自回归生成每次只产生一个新 token，但新 token 的 query 需要访问此前所有 token 的 K/V。为了避免每一步都重新计算历史状态，推理引擎会把历史 K/V 保存在 GPU 显存中，这就是 KV Cache。

DeepSeek-V3 的配置包含 128 个 query heads，隐藏维度为 7,168。每个头的 NoPE key 为 128 维、RoPE key 为 64 维，value 为 128 维。因此每个头的 K/V 合计为 $192+128=320$ 个元素。若逐头缓存：

$$
N_{\mathrm{MHA}}=128\times(192+128)=40,960.
$$

上下文越长、并发序列越多，KV Cache 越容易成为显存容量和带宽的瓶颈。MQA 和 GQA 通过让多个 query head 共享 K/V 来降低缓存量，但仍然保存展开后的 K/V。MLA 则缓存生成这些 K/V 所需的共享低维表示，而不是缓存每个头的结果。

## 整体架构：压缩存储，按需恢复计算

MLA 的数据流可以拆成两条路径：

1. **KV 压缩路径**：输入隐状态经过 `wkv_a`，生成 512 维内容 latent 和 64 维 RoPE key；二者直接写入缓存。
2. **Query 与 Absorb 路径**：当前 token 生成每个头的 query。计算注意力时，把 K 投影吸收到 query，把 V 投影推迟到 latent 聚合之后，从而直接读取压缩缓存。

~~~mermaid
flowchart LR
    X["当前 token 隐状态 x"] --> Q["Query 路径：wq_a / wq_b"]
    X --> KV["KV 压缩路径：wkv_a"]
    KV --> C["512 维 latent c"]
    KV --> KR["64 维 RoPE key kR"]
    C --> CACHE["压缩 KV Cache"]
    KR --> CACHE
    Q --> QH["每头 qN / qR"]
    CACHE --> READ["读取 C 和 KR"]
    QH --> SCORE["Absorb K：投影移到 query"]
    READ --> SCORE
    SCORE --> SOFTMAX["Softmax"]
    SOFTMAX --> AGG["对 C 加权聚合"]
    AGG --> VPROJ["Absorb V：聚合后做 V 投影"]
    VPROJ --> OUT["拼接 128 个头，经 wo 输出投影"]
~~~

关键变化是缓存边界：普通路径会把每个头的 K/V 展开后存储；MLA 则只把 $c_t$ 和 $k_t^R$ 写入缓存。解码时，128 个头读取同一份压缩缓存，但各自计算注意力分数和权重。

## 核心组件：从 7,168 维输入到 576 维缓存

### 1. KV 压缩：内容与位置分开处理

对当前 token 的隐状态 $x_t$，`wkv_a` 将它投影到两路：

$$
c_t=\operatorname{RMSNorm}(x_t W_a^\top)
\in\mathbb{R}^{512},
\qquad
k_t^R=\operatorname{RoPE}(x_t W_R^\top)
\in\mathbb{R}^{64}.
$$

- $c_t$ 是共享的内容 latent，经过 RMSNorm 后用于生成各头的 K 和 V。
- $k_t^R$ 是解耦出来的位置键，经过 RoPE 后保留位置信息。
- 每个 token 只生成一份 $c_t$ 和一份 $k_t^R$，不随 128 个注意力头复制。

512 维 latent 并不是某个头的 K 或 V，而是所有头共享的低维表示。每个头的 K/V 都可以由它通过不同的线性投影得到。

### 2. 展开路径：如果按头恢复 K/V，会存多少？

官方实现中的 naive 路径会使用每个头独立的 K、V 投影矩阵。对第 h 个头：

$$
k_{h,t}^N=c_t W_{K,h}^\top
\in\mathbb{R}^{128},
\qquad
v_{h,t}=c_t W_{V,h}^\top
\in\mathbb{R}^{128}.
$$

内容键与共享的位置键拼接：

$$
k_{h,t}=[k_{h,t}^N;k_t^R]
\in\mathbb{R}^{192}.
$$

若将每个头的 K/V 都写入缓存，每 token 的元素数就是：

$$
N_{\mathrm{naive}}
=128\times(192+128)
=40,960.
$$

[![MLA 展开路径：7168 维输入分成 Q 和 KV 两路，Q 经 1536 维瓶颈生成 128 个头，512 维 KV latent 展开为逐头 K 和 V，另有共享的 64 维位置键](/images/deepseek-v3-mla/mla.svg)](/images/deepseek-v3-mla/mla.svg)

图中的 Q 路低秩投影是模型结构本身的一部分：输入先经过 `wq_a` 的低秩瓶颈，再由 `wq_b` 生成各头 query。这里的 LoRA 表示低秩分解，不是推理时额外挂载的微调适配器。

### 3. Absorb K：把 K 投影从历史缓存移到 query 一侧

逐头展开 K 的问题在于：历史 token 的 $c_s$ 每次都会经过相同的 $W_{K,h}$，但这些投影结果必须为每个头分别缓存。

利用矩阵乘法结合律，可以把投影换到当前 query 一侧。以下使用行向量。第 h 个头的 NoPE query 为 $q_h^N$，维度是 1×128；K 投影矩阵 $W_{K,h}$ 的形状为 128×512。先计算：

$$
q_h'=q_h^N W_{K,h}
\in\mathbb{R}^{1\times512}.
$$

设缓存矩阵 C 的形状为 L×512，每一行对应一个历史 token 的 latent。展开路径的内容分数为：

$$
s_h^N=q_h^N(CW_{K,h}^\top)^\top.
$$

重新结合后：

$$
\boxed{s_h^N=q_h'C^\top}.
$$

历史 token 不再需要保存 $CW_{K,h}^\top$，只要保存共享的 C。K 投影被吸收到当前 query 中，这一步称为 **Absorb K**。

RoPE 部分不能这样合并进 latent：位置旋转依赖 token 位置，因此 64 维 $k_s^R$ 单独缓存、单独打分。两路分数相加后再做一次 softmax：

$$
P_h=
\operatorname{softmax}\left(
\frac{
q_h'C^\top+q_h^R(K_R)^\top
}{
\sqrt{d_{\mathrm{nope}}+d_{\mathrm{rope}}}
}
\right)
\in\mathbb{R}^{1\times L}.
$$

其中 $K_R$ 的形状为 L×64，$q_h^R$ 是当前头经过 RoPE 的 64 维 query，缩放维度为 $128+64=192$。两路分数必须在同一个 softmax 之前相加，不能分别 softmax 后再合并。

### 4. Absorb V：先聚合 latent，再做 V 投影

V 路也可以利用线性变换的结合律。展开路径先把每个位置的 latent 投影为 V，再根据注意力权重聚合：

$$
o_h=P_h(CW_{V,h}^\top).
$$

由于 $W_{V,h}$ 与序列位置无关，可以先聚合 latent：

$$
z_h=P_h C
\in\mathbb{R}^{1\times512},
$$

再做 V 投影：

$$
\boxed{
o_h=z_hW_{V,h}^\top
=P_h(CW_{V,h}^\top)
}
\in\mathbb{R}^{1\times128}.
$$

这一步称为 **Absorb V**。它避免把历史 latent 逐 token 展开成每个头的 V，再将这些 V 读入缓存。

最后将 128 个头的输出拼接成 16,384 维向量，通过 wo 投影回模型隐藏维度：

$$
y=\operatorname{Concat}(o_1,\ldots,o_{128})W_O^\top
\in\mathbb{R}^{1\times7168}.
$$

[![MLA 压缩解码：128 个查询头共读 512 维 latent 缓存和 64 维位置键缓存；内容与位置分别打分，合并后做一次 softmax，再对 latent 加权并投影输出](/images/deepseek-v3-mla/mla-absorb.svg)](/images/deepseek-v3-mla/mla-absorb.svg)

## 工作流程：一次解码到底读写了什么？

一次 token 解码可以按以下顺序理解：

1. 当前隐状态 $x_t$ 生成 query，并通过 $wkv_a$ 得到 $c_t$ 和 $k_t^R$。
2. 将 $c_t$ 与 $k_t^R$ 追加到两份压缩缓存中。缓存长度 $L$ 包含当前 token。
3. 对每个 query head，将 NoPE query 乘以该头的 K 投影矩阵，得到 512 维 $q_h'$。
4. 使用 $q_h'$ 与缓存 $C$ 计算内容分数，使用 RoPE query 与 $K_R$ 计算位置分数。
5. 两路分数相加并沿序列长度做 softmax，得到该头的注意力权重 $P_h$。
6. 用 $P_h$ 对 512 维 latent 缓存加权求和，再乘该头的 V 投影矩阵。
7. 拼接 128 个头的输出，经 wo 映射回 7,168 维。

MLA 的压缩不是在注意力输出后再做一次压缩，而是改变了 K/V 投影与注意力计算的执行顺序。**历史缓存始终是 512 维内容 latent 加 64 维位置键；每个头的差异体现在 query、投影矩阵和注意力权重中。**

## 性能与容量：MLA 比 MHA、MQA、GQA 省多少？

固定 128 个 query heads，沿用 DeepSeek-V3 的每头维度：K 为 192 维，V 为 128 维。MHA 为每个 query head 保存一份 K/V；MQA 所有 query head 共享一份；GQA 这里以 8 个 KV heads 为例，每 16 个 query heads 共享一份。MLA 则保存 512 维 latent 和 64 维位置键。

每层每个 token 的缓存元素数为：

$$
N_{\mathrm{KV}}=n_{\mathrm{KV}}(192+128),
\qquad
N_{\mathrm{MLA}}=512+64=576.
$$

| 注意力方式 | KV 元素 / token / 层 | BF16 字节 / token / 层 | 32K token / 层 | MLA 相对该方案 |
| --- | ---: | ---: | ---: | ---: |
| MHA（128 个 KV heads） | 40,960 | 81,920 | 2,560 MiB | 节省 98.59% |
| MQA（1 个 KV head） | 320 | 640 | 20 MiB | 多占 80% |
| GQA（8 个 KV heads） | 2,560 | 5,120 | 160 MiB | 节省 77.50% |
| MLA（Absorb） | 576 | 1,152 | 36 MiB | — |

BF16 每元素 2 字节，32K 按 32,768 个 token 计算，不含分页、对齐和元数据。以单条 32K 序列的一层为例，MLA 比 MHA 少用 2,524 MiB，比 8-head GQA 少用 124 MiB；但比 MQA 多用 16 MiB。

这张表说明 MLA 的定位不是在所有场景下都比 MQA 更省，而是在保持多头注意力表达能力的同时，大幅降低相对于 MHA/GQA 的缓存开销。MQA 的缓存更小，但所有 query heads 共享同一组 K/V，表达能力与 MLA 不同。

上表是完整一层的逻辑容量。官方参考实现采用张量并行时，展开后的 K/V 可以按本地 query heads 分片；压缩 latent 和位置缓存则可能在各 rank 上各存一份。因此，单卡显存不能简单地用整层逻辑容量除以 GPU 数量，必须结合实际实现的缓存布局计算。

## 工程边界：缓存更小，不代表注意力计算也更少

### 1. MLA 不改变注意力对上下文长度的线性扫描

Absorb 改变了矩阵乘法的执行顺序，但每个 query 仍然需要访问长度为 L 的历史缓存。单 token 解码时，注意力仍然需要对所有可见位置打分并聚合，因此随上下文长度 L 线性增长。

这与 DSA 的目标不同：MLA 压缩的是每个 token 的缓存表示，DSA 则通过 Indexer 选择一部分历史 token，让 Core Attention 只访问 top-k 位置。二者解决的是不同层次的问题，可以叠加使用。

### 2. Absorb 可能增加单位置的算术量

只比较沿历史长度 L 扫描的矩阵乘加，普通展开路径每头每位置大致需要：

- 内容 K 点积：128 MAC
- RoPE K 点积：64 MAC
- V 加权聚合：128 MAC

合计约 320 MAC。

Absorb 路径每头每位置大致需要：

- 512 维 latent 内容打分：512 MAC
- 64 维 RoPE 位置打分：64 MAC
- 512 维 latent 加权聚合：512 MAC

合计约 1,088 MAC。这里没有把当前 token 每头一次性的 $q_h^N W_{K,h}$ 投影算入每个历史位置，也没有计入 softmax、输出 V 投影等其他开销。

因此，MLA 的核心收益是**减少历史 K/V 的存储与读取**，不是保证每个位置的乘加数更少。实际速度取决于缓存读带宽、矩阵形状、数据复用和 kernel 实现。

### 3. 数值等价不代表浮点结果逐位相同

在实数运算中，Absorb K/V 与逐头展开路径由矩阵乘法结合律保证等价。但在实际 GPU 上，矩阵乘法的分组顺序、累加精度、舍入与量化方式可能不同，因此两条路径的输出不一定逐位一致。若使用低精度 KV Cache，还需要单独验证误差和模型质量。

### 4. 需要专用 Kernel 才能兑现数据布局优势

参考实现能够清楚表达 MLA 的数学语义，但它不一定是最高效的执行方式。实际推理框架还需要处理：

- 压缩 latent 与 RoPE key 的缓存布局和对齐；
- 多 query heads 对同一份 latent 的复用；
- K 投影吸收到 query 后的矩阵形状；
- 长序列读取、softmax 与 latent 聚合的融合；
- 张量并行下缓存复制或分片带来的显存开销。

因此，评估 MLA 性能时，应区分普通张量算子参考路径与 [FlashMLA](https://github.com/deepseek-ai/FlashMLA) 这类专用内核。相同的 576 维逻辑缓存，在不同 kernel 中可能产生不同的显存流量与吞吐。

## 总结

MLA 的关键不是简单地把 KV 降到 576 维，而是把 K/V 的线性投影重新安排到注意力计算的两侧：

- **KV 压缩**：每个 token 只缓存 512 维内容 latent 和 64 维 RoPE key。
- **Absorb K**：将每个头的 K 投影移动到当前 query 一侧，直接对共享 latent 打分。
- **Absorb V**：先用注意力权重聚合 latent，再做每个头的 V 投影。
- **实际收益**：相对 128-head MHA，逻辑 KV Cache 从 40,960 个元素降至 576 个；但注意力仍需扫描历史位置，计算量和实际延迟取决于 kernel 与缓存布局。

一句话概括：**MLA 用共享低维 latent 保存历史信息，再通过 Absorb 把多头 K/V 的计算推迟到真正需要它们的时候。**

## 参考资料

- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V3 官方推理实现：MLA.forward](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L396)
- [DeepSeek-V3 官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)
