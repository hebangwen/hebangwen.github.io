---
title: 长上下文压缩：六家开源模型把历史放在哪里
date: 2026-12-07 11:30:00
tags:
  - DeepSeek
  - Qwen
  - Kimi
  - GLM
  - Llama
  - ERNIE
  - MiniMax
  - StepFun
  - LLM
  - Attention
  - 线性注意力
  - 稀疏注意力
  - KV Cache
  - 长上下文
categories:
  - AI
  - Deep Learning
math: true
published: false
---

1M token 的 KV cache，按各家 config 复算：GLM-5.2 在 BF16 下要 88 GiB，Kimi K3 要 27 GiB，DeepSeek-V4.1-Flash 的官方 FP4 口径是 0.89 GB。三个模型都宣称百万级上下文，最贵和最省差约 100 倍。

差距来自三种互不替代的选择：每个 token 存多少、每个 query 读多少、训练时见过多长。共享 KV 头（GQA）和低秩缓存（MLA）动第一个；滑窗、稀疏选择、线性状态动第二个；RoPE 缩放和 NoPE 动第三个。六家在这三笔账上切的位置不同，2026 年的共同点是把几种读法混进同一组层里。

## 三笔账

容量最容易算。自回归解码要把历史 token 的 K、V 留在显存里，全注意力每层每 token 的缓存是 `2 × n_kv_heads × d_head` 个数，乘上层数就是总量。DeepSeek 的 MLA 只存一份 512 维 latent 加 64 维位置键，每层每 token 576 个数，不再按头展开（推导见 [MLA 一文](/2026/11/30/deepseek-v3-mla/)）。

计算是第二项。prefill 的注意力是 $O(L^2d)$，解码每个 token 要读全部历史缓存。稀疏注意力把读取量压到 $k$ 个位置，线性注意力把历史压进固定状态，省的都是这一项。

位置是第三项。模型在 8K 上训练、在 128K 上使用，需要 RoPE 缩放或 NoPE 把位置信号外推。位置编码不改变缓存大小，决定的是标称长度能否兑现。

表 1 把六家的每 token 缓存放在一起。数字按 config 复算，BF16；V4.1 是官方 FP4 口径，不含 indexer cache、分页和量化。

| 模型 | 读法（层数） | 每 token KV | 1M 占用 |
| --- | --- | ---: | --- |
| ERNIE 4.5 300B | 54 层 · GQA-8 | 216 KiB | 216 GiB（训练 128K） |
| Llama 4 Scout | 48 层 · GQA-8 + 局部 8192 | 192 KiB | 49 GiB（局部层只存 8192） |
| GLM-5.2 | 78 层 · MLA-256 + DSA | 87.8 KiB | 88 GiB（不含 indexer） |
| DeepSeek V3.2 | 61 层 · MLA + DSA | 68.6 KiB | 68.6 GiB |
| Kimi K2.6 | 61 层 · MLA | 68.6 KiB | 68.6 GiB |
| Kimi K3 | 93 层（24 MLA）· KDA + MLA | 27 KiB | 27 GiB + 0.4 GB 状态 |
| Qwen3-Next | 48 层（12 全注意力）· GDN + 全注意力 | 24 KiB | 24 GiB + 72 MiB 状态 |
| Qwen4-35B-A3B | 40 层（10 QSA）· GDN + QSA | 20 KiB | 20 GiB + 60 MiB 状态 |
| Kimi Linear 48B | 27 层（7 MLA）· KDA + MLA | 7.9 KiB | 7.9 GiB + 40 MiB 状态 |
| DeepSeek V4.1-Flash | 40 层 · CSA2 + FP4 | 890 B（全局 KV） | 0.89 GB（官方口径） |

1M 列默认按每 token 数字乘以 1,048,576；Llama 4 按 hybrid cache 算，36 个局部层只保留 8192 token，12 个全局层才随长度增长。这一列不代表模型在该长度可用，训练长度见括号内的说明。MLA 的 576 个数是每层一份 latent，已经包含 K 和 V，不能再乘 2。

表里的差距来自四个层面。Llama 3.1 70B 如果按 64 个 KV 头存，每 token 是 2.5 MiB；GQA-8 压到 320 KiB，差 8 倍。同样 61 层，GQA-8 要 244 KiB，MLA 只要 68.6 KiB，再差 3.6 倍。混合架构把“要存 KV 的层”从 48 层减到 12 层，每 token 掉到 24 KiB。线性状态完全不存 KV，代价是状态容量固定。

## 容量：共享 KV 头与低秩缓存

GQA 是 Llama 2 之后的默认答案。Llama 3/4、Qwen2.5/3、GLM-4.5、ERNIE 4.5 多数把 KV 头放在 8 个：Llama 3.1 405B 是 128 个 query 头配 8 个 KV 头，Qwen3-32B 是 64/8，Qwen3-235B 是 64/4，GLM-4.5 是 96/8，ERNIE 4.5 是 64/8。头数比就是缓存压缩比，8 个 KV 头对应 8 到 16 倍。

MQA 走到另一个极端：所有 query 头共用一对 K/V，缓存降到 $1/n$（n 是 query 头数），表达力损失也最大。GQA 取中间值，把 query 头分组，每组一对 K/V。DSA 在实现上又把 MLA 切到 MQA 模式，128 个 query 头共读同一份 latent，每条 KV entry 被更多 query 复用，gather 才好写。

MLA 直接压缩 K、V，把两者投影到 512 维 latent，所有头共用一份缓存，解码时用 absorb 把 K 投影折进 query、V 投影折到输出侧。DeepSeek-V2 报的 KV cache 降幅是 93.3%，V3 沿用同一套 576 维配置。Kimi K2、GLM-5、ERNIE 5.5 Flash 的 config 里都能看到 `kv_lora_rank: 512`。

MLA 压的是容量和读带宽，注意力的 $O(L^2)$ 形状不变。解码仍要对 576 维 latent 做点积，每个 query 头都要算。GLM-5 的 MLA-256 把 head dim 提到 256、头数设为 64，这是为 decode 端做的取舍；Kimi K3 的 24 个 MLA 层则不用 RoPE（`mla_use_nope: true`），把位置交给前面的 KDA。

量化和结构压缩可以相乘。DeepSeek V3/V4 在部署侧把 latent 存成 FP8，V4.1 到 FP4；ERNIE 4.5 在推理侧把 KV 量化到 4/8 bit，容量再除 2 到 4。V4.1 的 890 B/token 还叠加了跨层复用，CLA 那条线报过 2 倍压缩。

## 计算：滑窗与稀疏选择

容量压到 68 KiB 后，1M 的 KV 仍是 68 GiB，继续往下只能让每个 query 少读。

滑窗出现得最早。Mistral 7B 把窗口定在 4096，Llama 4 把局部层切成 8192 的块，块内因果，跨块交给全局层。滑窗把局部层的读取量和缓存都封顶，全局层仍要全量 KV；Llama 4 的 36 个局部层只存 8192 token，12 个全局层随长度涨，1M 时约 49 GiB。

[![六种注意力掩码：全注意力、滑动窗口、分块局部、token 级 top-k、块级 top-k、线性状态](/images/longctx/longctx-masks.svg)](/images/longctx/longctx-masks.svg)

图 1 把六种读法画成 16×16 的掩码。全注意力读完整前缀；滑窗只读最近 4 个；Llama 4 的局部层在 4 token 的块内因果；DSA 每个 query 选 3 个散点；QSA 按块选，块内全读；线性状态让所有 query 读同一个固定状态。真实长度下块和窗口都大得多，这里只保留形状。

NSA 在 2025 年把稀疏做成可训练的三个分支：块压缩、块选择、滑窗，三路输出按学习到的门融合，64K 上相对全注意力报 9 倍前向、11.6 倍解码加速。DSA 跳过块压缩，用 64 头 × 128 维的 lightning indexer 给每个历史 token 打分，取 top-2048 再做 MLA 注意力。128K 时 core attention 只读 1.6% 的位置，indexer 仍要扫全前缀。按 64×128 的打分维度算，每个 query 的 indexer 是 1.07e9 次乘加，core attention 是 2.85e8 次，前者是后者的 3.7 倍；两条成本曲线在约 34K 交叉，短上下文下 DSA 不划算。

DSA 的代价落在容量上。每个 token 每层多存 128 个 FP8 key 和一个 scale，约 132 B；61 层多出 8 KiB 左右，相对 MLA 的 35 KiB FP8 缓存是 23% 的增量，省下的是计算和读带宽。

GLM-5 直接采用了 DSA + MLA 的组合，用 20B token 做稀疏适配；GLM-5.2 的 IndexShare 把 indexer 从每层一次改成每 4 层一次，后 3 层复用 top-k，1M 下每 token FLOPs 降 2.9 倍。官方口径：IndexShare 不减少 KV，只减少 indexer 的计算，这也是 GLM-5.2 在 1M 上仍要靠 KV offload 的原因。

Qwen4 的 QSA 把粒度从 token 改成 4 token 一块。indexer 是 4 个 query 头、1 个共享 KV 头、head dim 128，先给块打分，再取 512 块（2048 token）。块级打分把 indexer 的点积量降到 token 级的四分之一，代价是块内位置必须整块读，块越大，检索粒度越粗。

MoBA 是另一条块级路线：KV 按 512 token 分块，每个 query 用门控选 top-k 块，10M 长度下稀疏度 95%。QSA 把块压到 4 token，索引更窄，适合夹在线性层之间。

DeepSeek V4 把“压缩”和“稀疏”串成两步。CSA 先按 4:1 把 KV 压成 entry，再在 entry 上取 top-k（Pro 是 1024）；HCA 压到 128:1 后不做选择，直接 dense 读，负责全局信号。61 层里 HCA 与 CSA 交替，首两层和末层例外。1M 下 V4-Pro 的单 token FLOPs 是 V3.2 的 27%，KV 是 10%。V4.1-Flash 再加跨层复用和 FP4，把全局 KV 压到 890 B/token。

## 常数内存：线性状态

线性注意力把历史压成递归状态，解码时从状态里取历史。以 GDN 为例：

$$
S\_{t}=S\_{t-1}\left(\mathrm{diag}(\alpha\_{t})-\beta\_{t}k\_{t}k\_{t}^{\top}\right)+\beta\_{t}v\_{t}k\_{t}^{\top},\qquad o\_{t}=q\_{t}^{\top}S\_{t}
$$

GLA 用对角门控，Mamba2 把状态转移简化成标量乘单位阵，DeltaNet 用 delta rule 做定向擦写，GDN 在 delta rule 上再加门控。Kimi 的 KDA 把 head 级的遗忘门细化到通道级，并给出 chunkwise 并行实现。这些变体的状态大小都与序列长度无关，训练靠分块并行把串行递归摊开。

2025 到 2026 年，这条线进入了开源权重。Qwen3-Next 是 3 层 GDN + 1 层全注意力，Qwen4 是 3 层 GDN + 1 层 QSA，Kimi Linear 是 3 层 KDA + 1 层 MLA，Kimi K3 把同一比例放大到 93 层（69 KDA + 24 MLA）。MiniMax-01 用 7 层 Lightning + 1 层 softmax，比例更激进。

[![七种模型的逐层注意力安排：Llama 4、Qwen3-Next、Kimi K3、Qwen4、DeepSeek V4、GLM-5.2、MiniMax-01 的前 24 层](/images/longctx/longctx-layers.svg)](/images/longctx/longctx-layers.svg)

图 2 把七组层摊开。Llama 4 是 3 层局部 + 1 层全局，Qwen3-Next 是 3 层 GDN + 1 层全注意力，Kimi K3 是 3 层 KDA + 1 层 MLA，Qwen4 是 3 层 GDN + 1 层 QSA，DeepSeek V4 是 HCA 与 CSA 交替，GLM-5.2 全层 DSA 但只有四分之一层跑独立 indexer，MiniMax-01 是 7 层 Lightning + 1 层 softmax。精确读历史的层在大多数模型里只占四分之一。

状态也要占显存。Qwen3-Next 的 36 层 GDN 按 FP32 约 72 MiB/序列，Qwen4 的 30 层约 60 MiB，Kimi Linear 的 20 层约 40 MiB，Kimi K3 的 69 层约 0.4 GB。它不随长度涨，但随 batch 线性涨，长上下文服务的显存账要把这部分算进去。

固定状态的短板在检索。它能记住摘要，记不住 1M 里的某一句原文；每 4 层留一层精确注意力，就是用 1/4 的 KV 换精确查找。3:1 成了今年最常见的比例，7:1 是更省内存的激进版本，两个比例都没有理论最优，取决于任务里“找原文”和“读全局”各占多少。

## 两条旁支：MiniMax 与 StepFun

MiniMax-01 是 456B 总参 / 45.9B 激活的 MoE，把线性比例推到 7:1。80 层里 70 层 Lightning、10 层 softmax，64 个 query 头配 8 个 KV 头，原生训练 1M、推理外推 4M。KV 只留 10 层，每 token 约 40 KiB，1M 时约 40 GiB；其余层用固定状态。它说明 3:1 不是下限：只要任务能接受更少的精确检索层，比例还可以往 7:1 走。

StepFun 的 Step-3 是 321B 总参 / 38B 激活的 MoE，走容量路线。MFA 让 64 个 query 头共用 1 个 K/V 头（head dim 256），query 先从 7168 维降到 2048 维再升到 64×256；每 token 每层只存 1 KiB，61 层约 61 KiB，和 MLA 同一量级。论文报每 token 注意力成本约为 DeepSeek V3 的 22%，计算量约四分之一，上下文做到 64K。MFA 把 MQA 的共享推到 1 个 KV 头，同时用低秩 query 保住 64 个头的表达力；这条路线没有稀疏和线性状态，纯靠容量和算术强度。

StepFun 在 2026 年的 Step-3.5 Flash 上换了方向：45 层、64 个 query 头配 8 个 KV 头，用 llama3 缩放从 131K 扩到 262K。MFA 那条容量路线没有延续到 Step-3.5 Flash，StepFun 又回到了 GQA。

MiniMax 用更少的精确层换更长的上下文，Step-3 用更少的 KV 头换更低的解码成本。两家没有进表 1：MiniMax 只有 10 层 KV，Step-3 的上下文只到 64K，和 1M 的横表放一起会失真。

## 位置：标称长度与外推

Llama 3.1 的 128K 是训出来的。上下文从 8K 分六个阶段扩到 128K，用了约 800B token，RoPE base 提到 500,000，config 里还留着 `rope_scaling: llama3, factor 8`。训练长度和推理长度由此分开：前者决定模型见过什么，后者决定位置编码能不能外推。

Llama 4 换了一个思路。48 层里 3 层是 8192 的局部块，1 层是全局 NoPE；NoPE 层不加位置编码，靠内容路由，RoPE 只留在局部层里。官方只训练到 256K，10M 是 NoPE 长度泛化后的外推结果。推理时还有一个只在 NoPE 层生效的温度调整：位置越远，query 乘的系数越大，抵消 softmax 在长上下文里变平的趋势。

DeepSeek 走的是部分 RoPE + YaRN。V3 在 4K 的基础上用 YaRN ×40 扩到 160K；V4 只对 64/512 维做 RoPE，用 YaRN ×16 从 64K 扩到 1M，另设 `compress_rope_theta: 160000` 给压缩后的位置。训练课程是 4K → 16K → 64K → 1M，前 1T token 仍用稠密注意力，到 64K 才引入稀疏。

Qwen3-Next 把 base 提到 1e7，只对 64/256 维做 RoPE，262K 不配 rope_scaling；Qwen3 是 1e6；Qwen4 用 mRoPE 接 1M。Kimi K2 用 YaRN ×32 从 4K 扩到 128K，K2.5 把倍率提到 64 到 256K；K3 和 Kimi Linear 则把 MLA 层的 RoPE 去掉，位置由 KDA 的衰减和卷积携带。GLM-5.2 把 base 提到 8e6，不配 scaling，直接训到 1M。ERNIE 4.5 的做法是分段重调 base：10k → 160k → 500k，从 8K 一路到 128K，不用 YaRN；ERNIE 5.0 从 8K 阶段就把 base 定在 1,000,000，5.5 Flash 又回到 YaRN ×16。

这些选择不改变每 token 的 KV，决定的是“1M”属于训练长度、外推声明，还是 config 里的一个上界。三者混在一起比较，就会把 10M 的声明和 128K 的训练当成同一件事。

## 六家对照

| 模型 | 上下文 | 注意力 | 位置 | 关键点 |
| --- | ---: | --- | --- | --- |
| DeepSeek V3.2 | 128K | MLA + DSA top-2048 | YaRN ×40 | token 级稀疏 |
| DeepSeek V4-Pro | 1M | CSA 4:1 + HCA 128:1 | 部分 RoPE 64 + YaRN ×16 | 先压缩再选择 |
| Qwen3-Next | 262K | 3 GDN : 1 全注意力 | θ 1e7，部分 RoPE 64/256 | 线性混合 |
| Qwen4 | 1M | 3 GDN : 1 QSA | mRoPE，θ 1e7 | 块级 indexer |
| Kimi K3 | 1M | 69 KDA : 24 MLA | NoPE | 生产级线性混合 |
| GLM-5.2 | 1M | MLA + DSA + IndexShare | θ 8e6 | 索引复用 |
| Llama 4 Scout | 256K 训 / 10M 称 | 3 局部 : 1 全局 NoPE | θ 500k + llama3 ×16 | iRoPE |
| ERNIE 5.5 Flash | 1M | dsv4_hybrid | YaRN ×16 | 采用同款混合 |

表 2 里能看到四种切法。DeepSeek 把容量和计算都压，同时保留 MLA 的精确打分；Qwen 和 Kimi 把大部分层换成线性状态，只留 1/4 做精确或稀疏查找；GLM 全层保留 MLA + DSA，用 IndexShare 摊索引成本，KV 不降，靠 offload 补；Llama 在这一代没有继续压 KV，GQA-8 保持不变，iRoPE 压的是局部层的读取量。

Kimi 和 GLM 的切换都有过渡。Kimi K2.5/K2.6 仍用 MLA + YaRN ×64，K3 才把 69 层换成 KDA；Kimi Linear 是 48B 的试验田。GLM 从 4.5 的 GQA-8 换到 5 的 MLA-256 + DSA，5.2 再加 IndexShare。ERNIE 的转身更彻底：4.5 是 GQA-8 + 分段重调 RoPE，128K；5.0 有 2.4T 参数和 128K，但技术报告没有披露注意力类型，权重也不开放；5.5 Flash 的 config 直接写 `experimental_attention_variant: dsv4_hybrid`，43 层、1 个 KV 头、head_dim 512、compress 128，和 DeepSeek V4 的骨架同源。

## 边界与讨论

表里的 KV 数字都是按 config 复算的算术值，不含分页、对齐、量化；Kimi K3 的 KDA 状态按 FP32 估，换 BF16 会减半。V4.1 的 890 B/token 是官方口径，和 BF16 的横表不能直接比。厂商标称的加速比也多是自测：NSA 的 9 倍是对 64K 全注意力和 A100，Kimi Linear 的 6.3 倍是 1M 解码、自己的 harness，Qwen4 的 7.6 倍是 kernel 级；这些数字拼不成一张榜。

RULER 把有效上下文定义为“还能超过 Llama2-7B 在 4K 上 85.6 分”的最长长度，并发现声称 ≥32K 的模型里只有一半能在 32K 保持。Llama 4 的 10M 只有 NIAH 和累计 NLL 的证据，没有 10M 上的 RULER；ERNIE 4.5 的 128K 在技术报告里没有 RULER/NIAH 数字。拿 config 里的 `max_position_embeddings` 当可用长度，会高估。

Indexer 是稀疏注意力新增的二次项。token 级 DSA 的 indexer 仍扫全前缀，128K 时每个 query 的打分成本是 core attention 的 3.7 倍；QSA 把粒度降到 1/4，CSA 降到 1/m，IndexShare 跳过 3/4 层，都是在压这一项。评价一个稀疏模型，要把 indexer 的 FLOPs 和它自己的 cache 单列，不能只看 top-k 覆盖了多少 token。

三种路线没有一种同时结清容量和计算：MLA 省容量不省计算，DSA 省计算不省容量，线性状态省两者但丢精确检索。2026 年的开源模型默认用混合架构，比例由工程取舍决定，没有理论最优。

读一个长上下文模型，先看 config 的五个字段：层数、KV 头数、head_dim、rope_scaling、layer_types 或 index_topk。算出每 token 的 KV 和 indexer cache，再看它在标称长度上的 RULER/NIAH。标称 1M 只说明位置编码能覆盖到 1M；能不能在 1M 上检索到目标，要看 RULER/NIAH 在 1M 附近的曲线。

## 参考链接

1. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
2. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
3. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)
4. [DeepSeek-V4 Technical Report](https://arxiv.org/abs/2606.19348)
5. [DeepSeek-V4.1 Technical Report](https://arxiv.org/abs/2609.19969)
6. [Qwen3-Next-80B-A3B-Instruct config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)
7. [Qwen4 仓库（含 config 与 README）](https://github.com/QwenLM/Qwen4)
8. [Qwen4 官方博客](https://huggingface.co/blog/qwen4)
9. [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)
10. [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
11. [Kimi K3 Technical Report](https://arxiv.org/abs/2607.24653)
12. [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471)
13. [GLM-5 Technical Report](https://arxiv.org/abs/2602.15763)
14. [GLM-5.2 官方博客](https://huggingface.co/blog/zai-org/glm-52-blog)
15. [Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
16. [Llama 4 官方博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
17. [ERNIE 4.5 Technical Report](https://ernie.baidu.com/blog/publication/ERNIE_Technical_Report.pdf)
18. [ERNIE 5.0 Technical Report](https://arxiv.org/abs/2602.04705)
19. [ERNIE 5.5 Flash Base config](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base/blob/main/config.json)
20. [Native Sparse Attention](https://arxiv.org/abs/2502.11089)
21. [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
22. [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)
23. [MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189)
24. [MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313)
25. [Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427)
26. [Step-3.5-Flash config](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/main/config.json)
27. [本站：DeepSeek-V3 的 MLA](/2026/11/30/deepseek-v3-mla/)
28. [本站：DeepSeek Sparse Attention](/2026/12/02/deepseek-sparse-attention/)
29. [本站：Qwen4 架构全解](/2026/11/03/qwen4-architecture/)