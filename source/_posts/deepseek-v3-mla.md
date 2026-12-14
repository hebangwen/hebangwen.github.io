---
title: DeepSeek-V3 的 MLA：每个 token 为什么只缓存 576 个数
date: 2026-11-30 21:30:00
updated: '2026-12-02 23:28:16'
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

DeepSeek-V3 有 128 个注意力头，但每层的 KV cache 可以只为每个 token 存 **576 个数**，而不是逐头展开后的 40,960 个。MLA（Multi-Head Latent Attention）先把 K 和 V 压进一份共享向量，解码时再用 `absorb` 调整乘法顺序：打分之前把 K 投影挪到 query 一侧，聚合之后才做 V 投影。历史 token 的 K 和 V 因此不必展开。

## 展开 MQA：512 维如何变成每头的 K 和 V

自回归解码一次只算一个新 token，历史 token 的 K 和 V 必须留在显存里。第一张图对应[官方推理代码](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)的 `naive` 分支。每个 token 只产出一份 512 维 latent 和一份 64 维位置键，K、V 按头展开后再写入缓存。

[![MLA 展开路径：7168 维输入分成 Q 和 KV 两路，Q 经 1536 维瓶颈生成 128 个头，512 维 KV latent 展开为逐头 K 和 V，另有共享的 64 维位置键](/images/deepseek-v3-mla/mla.svg)](/images/deepseek-v3-mla/mla.svg)

`wkv_a` 把 7168 维隐状态压成两份，内容进 RMSNorm，位置键单独旋转：

$$
c\_{t}=\operatorname{RMSNorm}\left(x\_{t}W\_{a}^{\top}\right)\in\mathbb{R}^{512},\qquad k^{R}\_{t}=\operatorname{RoPE}\left(x\_{t}W\_{R}^{\top}\right)\in\mathbb{R}^{64}.
$$

第 $h$ 个头的 K 和 V 是 latent 的两次投影，各 128 维，切片取自 `wkv_b.weight`：

$$
k^{N}\_{h,t}=c\_{t}W\_{K,h}^{\top}\in\mathbb{R}^{128},\qquad v\_{h,t}=c\_{t}W\_{V,h}^{\top}\in\mathbb{R}^{128}.
$$

位置键每 token 只有一份，旋转后广播到 128 个头，与内容键拼成 192 维：

$$
k\_{h,t}=\left[k^{N}\_{h,t}; k^{R}\_{t}\right]\in\mathbb{R}^{192}.
$$

缓存按头存放，长度 $L$ 时单层占：

$$
\text{kv cache}\_{\text{naive}}=L\times128\times(192+128)=L\times40960.
$$

按头展开让缓存体积回到 128 头 MHA 的量级。图中 Q 路标的 LoRA 指模型自带的 7168 → 1536 → 128 × 192 低秩分解，不是外挂的微调适配器。

## Absorb：解码直接读压缩缓存

[![MLA 压缩解码：128 个查询头共读 512 维 latent 缓存和 64 维位置键缓存；内容与位置分别打分，合并后做一次 softmax，再对 latent 加权并投影输出](/images/deepseek-v3-mla/mla-absorb.svg)](/images/deepseek-v3-mla/mla-absorb.svg)

图里 $C$ 的每一行是归一化后的 512 维 latent，$K_R$ 的每一行是旋转后的 64 维位置键。两份缓存都追加当前 token，所以图中的长度 $L$ 包含当前位置。128 个头读同一份缓存，但每个头仍有各自的注意力权重。

### 打分：把 K 投影移到当前 query

以下用行向量。对头 $h$，$W\_{K,h}$ 是 `wkv_b.weight` 中 $128 \times 512$ 的 K 切片。先把当前的 NoPE query 投影到 512 维：

$$
q'\_{h}=q^N\_{h}W\_{K,h}\in\mathbb{R}^{1\times512}.
$$

换一下乘法顺序，内容分数就能直接用缓存 $C$ 算：

$$
s^N\_{h}=q^N\_{h}(CW\_{K,h}^{\top})^{\top}=q'\_{h}C^{\top}.
$$

RoPE 旋转随位置变化，因此位置项单独打分。两路分数相加后，沿长度 $L$ 做一次 softmax：

$$
P\_{h}=\operatorname{softmax}\left(
\frac{s^N\_{h}+q^R\_{h}K\_{R}^{\top}}{\sqrt{d_\text{rope} + d_\text{nope}}}
\right)\in\mathbb{R}^{1\times L}.
$$

$q^R\_{h}$ 是旋转后的 64 维 query，分母里的 $d_\text{rope} + d_\text{nope} = 64 + 128 = 192$。

### 聚合：对 latent 加权之后再做 V 投影

先用注意力权重聚合缓存，得到 512 维的头输出中间量：

$$
z\_{h}=P\_{h}C\in\mathbb{R}^{1\times512}.
$$

再乘 `wkv_b.weight` 中 $128 \times 512$ 的 V 切片。由于 V 投影是线性的，结果等于先展开每个位置的 V 再聚合：

$$
o\_{h}=z\_{h}W\_{V,h}^{\top}=P\_{h}(CW\_{V,h}^{\top})
\in\mathbb{R}^{1\times128}.
$$

官方实现将 128 个头拼成 16,384 维，再用 `wo`（图中的 `o_proj`）映射回 7,168 维：

$$
y=\operatorname{Concat}(o\_{1},\ldots,o\_{128})W\_{O}^{\top}
\in\mathbb{R}^{1\times7168}.
$$

## MHA、MQA、GQA 与 MLA 的 KV cache 对比

固定 128 个 query 头，按 DeepSeek-V3 的[官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)取每个 K 头 192 维、每个 V 头 128 维。MHA 为每个 query 头存一对 K/V，MQA 让所有头共享一对，GQA（分组查询注意力）让组内的头共享一对。这里用 8 个 KV 头举例，每组 16 个 query 头。

每层每个 token 的缓存元素数由 KV 头数 $n\_{\mathrm{KV}}$ 决定；MLA 则存一份 512 维 latent 和一份 64 维位置键：

$$
N\_{\mathrm{KV}}=n\_{\mathrm{KV}}(192+128),\qquad{}
N\_{\mathrm{MLA}}=512+64=576.
$$

| 注意力 | 元素数 / token / 层 | BF16 字节 / token / 层 | 32K token / 层 | MLA 相对该方案 |
| --- | ---: | ---: | ---: | ---: |
| MHA（128 个 KV 头） | 40,960 | 81,920 | 2,560 MiB | 节省 98.59% |
| MQA（1 个 KV 头） | 320 | 640 | 20 MiB | 多占 80% |
| GQA（8 个 KV 头） | 2,560 | 5,120 | 160 MiB | 节省 77.50% |
| MLA（`absorb`） | 576 | 1,152 | 36 MiB | — |

BF16 每元素 2 字节，32K 指 32,768 个 token；数字不含分页、对齐和元数据。以一条 32K 序列的一层为例，MLA 比 MHA 少用 2,524 MiB，比 8 头 GQA 少用 124 MiB，但比 MQA 多用 16 MiB。

表中 MHA 的缓存大小与官方 `naive` 分支相同，两者都存 128 份展开的 K/V。这里算的是完整一层的逻辑容量；官方参考实现做张量并行时，展开缓存按本地头数分片，压缩缓存则在每个 rank 各存一份。

## 边界与讨论

`absorb` 在实数运算里与展开路径等价；浮点舍入和量化可能带来数值差异。它仍要给每个可见位置打分，单 token 解码的注意力开销仍随 $L$ 线性增长。只看沿 $L$ 扫描的打分和加权聚合，按普通矩阵乘法计，每头每位置的乘加数从 $128 + 64 + 128 = 320$ 增到 $512 + 64 + 512 = 1088$。省下的缓存空间，不能直接换算成相同倍数的吞吐或延迟收益。

评估推理框架时，先用缓存 dtype 和并行布局核对每卡的实际 KV 池，再固定 batch、上下文长度和精度测解码速度。尤其要区分普通张量运算的参考路径和 [FlashMLA](https://github.com/deepseek-ai/FlashMLA) 这类专用内核：它们即使读的是同一种 latent，实际显存流量也取决于内核如何复用数据。

## 参考链接

- [DeepSeek-V2：MLA 与解耦 RoPE 的推导](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V3 官方推理实现：`MLA.forward`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L396)
- [DeepSeek-V3 官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)
