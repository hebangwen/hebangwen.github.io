---
title: DeepSeek Sparse Attention：从 Indexer 到稀疏 Attention Kernel
date: 2026-12-02 23:55:00
tags:
  - DeepSeek
  - LLM
  - Attention
  - KV Cache
  - 稀疏注意力
categories:
  - AI
  - Deep Learning
math: true
---

DeepSeek-V3.2 相对 V3.1-Terminus 只改了一处架构：把稠密注意力换成 DeepSeek Sparse Attention（DSA）。一个轻量 indexer 给每个 query token 的前缀所有位置打分，core attention 只读分数最高的 **2048** 条 KV entry，注意力复杂度从 O(L²) 降到 O(L·k)。H800 集群上 128K 上下文的解码成本从每百万 token 约 2.15 美元降到约 **0.26 美元**，各 benchmark 与稠密版持平，API 价格同步下调超过一半。同一套 indexer 加 top-k 的框架后来被 GLM-5、Naive-N0.5-Flash 等模型采用。

<!-- more -->

- 论文：[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)
- 官方实现：[DeepSeek-V3.2-Exp inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py)
- 前置阅读：[DeepSeek-V3 的 MLA](/2026/11/30/deepseek-v3-mla/)

---

## 1. 为什么需要 DSA：MLA 压缩了缓存，却没有消除注意力计算

MLA 的逻辑缓存由 512 维压缩 latent 与 64 维 RoPE key 组成，共 576 个数（见[本站 MLA 一文](/2026/11/30/deepseek-v3-mla/)）；但“576 个数”不等于 576 字节。以 vLLM 的一种 FP8 cache 布局为例，512 个 FP8 latent 占 512 B，4 个 FP32 scale 占 16 B，64 个 BF16 RoPE key 占 128 B，合计约 656 B/token。打分仍要扫过全部可见位置：每个位置上每个头做 576 次乘加打分、512 次乘加聚合，128 个头叠起来，prefill 仍随 L 二次增长，解码仍随 L 线性增长。128K 上下文里这部分是推理成本的大头。

稀疏注意力此前有两条路线。固定窗口与滑动窗口只保留近邻 token，窗口外的长距离依赖直接丢掉。NSA（Native Sparse Attention，2025 年 2 月）走块级路线：KV 先按块压缩，压缩、块选择、滑窗三个分支并行，块大小对齐 GPU tile。DSA 走第三条路：不压块，在原始 KV entry 上做 token 级选择，选择权交给一个单独训练的 indexer。

这条路有三个约束。打分器本身要比注意力便宜一个量级，否则省下的计算会被选择吃掉。选择要在训练中和主注意力的分布对齐，否则模型稀疏化之后不知道该看哪里。kernel 层面每条 KV entry 要被多个 query 共享，gather 才写得高效。

## 2. 整体架构：Indexer 选择，Core Attention 计算

DSA 可以拆成三个连续阶段，而不是一个“把 Attention 改成 Top-k”的黑盒：

1. **Indexer**：对当前 query 可见的历史 token 逐个打分，得到重要性分数；
2. **Top-k Selector**：从分数中选出至多 k 个位置，形成稀疏索引集合；
3. **Core Attention**：只在选中的 KV entry 上执行真正的注意力计算。

\`\`\`mermaid
flowchart LR
    H["当前隐藏状态 h_t"] --> Q["Indexer Query 投影"]
    H --> W["Head Weight 投影"]
    X["历史隐藏状态 h_s"] --> K["共享 Indexer Key 投影"]
    Q --> SCORE["64 头点积 + ReLU + 加权求和"]
    K --> SCORE
    W --> SCORE
    SCORE --> TOPK["Top-k Selector<br/>k = 2048"]
    TOPK --> IDX["稀疏位置索引"]
    H --> MLAQ["MLA Query 路径"]
    CACHE["MLA KV Cache<br/>512 latent + 64 RoPE"] --> GATHER["按索引读取 KV"]
    IDX --> GATHER
    MLAQ --> CORE["Sparse Core Attention"]
    GATHER --> CORE
    CORE --> OUT["Attention Output"]
\`\`\`

这套结构的关键不是“让每一步都变稀疏”，而是用一个相对便宜的 Indexer 先决定哪些位置值得访问，再把昂贵的注意力计算限制在这些位置上。每层有独立的 Indexer；每个 query 的选择也独立进行，因此同一个历史 token 在不同层、不同 query 中可以有不同的入选结果。

## 3. Indexer：如何用一个轻量打分器筛选历史 Token

indexer 给每个 (t, s) 位置对算一个标量分数：64 个 indexer 头各自把 query 向量与该位置的共享键向量点积，过 ReLU，再按每头权重求和。

$$
I\_{t,s}=\sum\_{j=1}^{H^{I}}w^{I}\_{t,j}\thinspace\mathrm{ReLU}\left(q^{I}\_{t,j}\cdot k^{I}\_{s}\right)
$$

$H^{I}=64$ 是 indexer 头数。$q^{I}\_{t,j}\in\mathbb{R}^{128}$ 由 $wq\_b^{I}$ 从 qr 投影得到，qr 是 MLA 查询路径 $wq\_a$ 加 RMSNorm 之后的 1536 维瓶颈，indexer 不另算一份查询。$w^{I}\_{t,j}$ 由 `weights_proj` 从 $h_{t}$ 输出。$k^{I}\_{s}\in\mathbb{R}^{128}$ 由 `wk` 从 $h_{s}$ 投影后过 LayerNorm，每个 token 一份，64 个头共用。论文选 ReLU 是为了吞吐。

[官方推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py#L435)里 q 与 k 各切前 64 维做 RoPE、后 64 维不做，indexer 的 RoPE 布局是 non-interleaved，与 MLA 的 interleaved 不同。进 FP8 量化之前 q 和 k 先各过一次 Hadamard 变换，把离群值摊开。k 以 FP8 e4m3 写入缓存，每 128 个元素配一个 fp32 scale。打分是一次 FP8 矩阵乘：权重先乘 $64^{-0.5}$ 和 q 的量化 scale，再乘 $128^{-0.5}$。取 top-k 之后，张量并行下 indices 从 rank 0 广播到其余 rank 并断言一致。

[![Lightning indexer 结构：qr 与 h_t 经三路投影得到 64 乘 128 的查询、128 维共享键与 64 个头权重，逐位打分做 ReLU 加权求和后取 top-2048；下方把 128K 前缀画成 1024 格，选中的 2048 个 token 标为 16 格](/images/deepseek-dsa/dsa-indexer.svg)](/images/deepseek-dsa/dsa-indexer.svg)

选择逐 query、逐层独立进行：每层有自己的 indexer 权重，同一位置在不同层的入选结果可以不同。

## 4. Sparse Core Attention：从 Top-k 索引到 MLA 计算

拿到分数后，core attention 只在入选位置集合上做注意力：

$$
\mathbf{u}\_{t}=\mathrm{Attn}\left(\mathbf{h}\_{t},\ \{\mathbf{c}\_{s}\mid I\_{t,s}\in\mathrm{Top\text{-}k}(I\_{t,:})\}\right)
$$

$\mathbf{c}\_{s}$ 是 MLA 的 512 维 latent 加 64 维位置键。概念上可以把它理解为在 MLA 的完整打分上加 -inf 掩码，未入选位置在 softmax 之前被排除，聚合只对入选的 $\\mathbf{c}_{s}$ 求和。但要注意 Python reference 与高效稀疏 kernel 的区别：官方 reference 的 prefill 路径先用 dense einsum 计算完整 attention scores，再施加 top-k mask；decode 路径也先对完整 latent cache 计算 scores，再 mask。因此 reference 主要表达稀疏注意力语义，并不意味着已经避免了 dense 打分。实际加速依赖专门优化的 sparse attention kernel。

从架构设计看，DSA 复用 MLA 的共享 latent KV（可视作 MQA 式设计）：多个查询头共享同一份压缩 KV，利于 kernel 复用 KV entry。需要区分这种架构层面的共享，与 prefill/decode 的具体计算路径。官方 Python reference 在带 mask 的 prefill 分支中以 MHA 形式展开 attention scores，再施加稀疏 mask；decode 则利用 MLA absorb，在 latent 空间计算 scores。因而不宜笼统地说 V3.2 全程运行同一种 MQA kernel。

[![一层里的数据流：h_t 分 indexer 与 MLA 查询两路，indexer 输出 indices，与查询一起进入 MQA 模式的 core attention，只读选中的 latent 缓存；右侧按 config 维度对比每位乘加数与每 token 缓存元素数](/images/deepseek-dsa/dsa-layer.svg)](/images/deepseek-dsa/dsa-layer.svg)

### Prefill 与 Decode：稀疏语义相同，执行路径不同

需要把架构上的共享 latent KV 与具体 kernel 路径区分开。DSA 在模型设计上复用 MLA 的压缩 KV 表示；但 Prefill 和 Decode 的计算形态并不完全相同：

- **Prefill**：一次处理多个 query。官方 Python reference 的带 mask 路径先展开 dense attention scores，再用 Indexer 的 top-k 结果施加稀疏 mask。
- **Decode**：每次处理新 token，官方 Python reference 利用 MLA absorb，在 latent 空间计算 scores，再按 top-k 结果屏蔽未入选位置。

这也解释了为什么不能仅凭 Python reference 的 mask 代码判断真实稀疏 kernel 的性能。Reference 便于表达数学语义和验证结果；避免 dense score 计算、减少 KV 读取与 gather 开销，需要专门优化的稀疏 kernel。

## 5. 训练：先让 Indexer 学会“看哪里”，再联合稀疏化模型

起点是已把上下文扩到 128K 的 V3.1-Terminus checkpoint，继续预训练分两阶段，数据分布与 V3.1 的那次 128K 扩展完全一致。

第一阶段只训 indexer，其余参数冻结。目标分布来自主注意力：第 t 个 query 的注意力分数沿头求和，再沿序列方向 L1 归一化，得到 $p\_{t,:}$。损失是两者的 KL 散度：

$$
\mathcal{L}^{I}=\sum\_{t}\mathbb{D}\_{\mathrm{KL}}\left(p\_{t,:}\ \middle|\ \mathrm{Softmax}(I\_{t,:})\right)
$$

学习率 $10^{-3}$，训 1000 步，每步 16 条 128K 序列，共 2.1B token。

第二阶段引入 top-k 选择，全部参数一起训。KL 损失限制在入选集合 $\mathcal{S}\_{t}$ 上：

$$
\mathcal{L}^{I}=\sum\_{t}\mathbb{D}\_{\mathrm{KL}}\left(p\_{t,\mathcal{S}\_{t}}\ \middle|\ \mathrm{Softmax}(I\_{t,\mathcal{S}\_{t}})\right)
$$

indexer 的输入从计算图上 detach，indexer 只吃 $\mathcal{L}^{I}$ 的梯度，主模型只被语言模型损失优化，两个损失互不回传。学习率 $7.3\times10^{-6}$，k 取 2048，训 15000 步，每步 480 条 128K 序列，共 943.7B token。两阶段合计约 946B token，约为 V3 预训练 14.8T 的 6%。

## 6. 性能评估：精度、成本与复杂度的三笔账

### 设置与口径

对照对象是 V3.1-Terminus，训练配置刻意对齐，后训练策略也相同，benchmark 于 2025 年 9 月评测。成本数字来自实际部署的服务：H800 集群，按每 GPU 小时 2 美元计价；短序列 prefill 并非完全不执行 DSA 的选择逻辑，而是采用 masked MHA 计算路径模拟 DSA：仍依据 indexer 的 top-k 结果施加稀疏 mask，只是短上下文下这种路径效率更高。

### 主结果：与稠密版持平

| Benchmark | V3.1-Terminus | V3.2-Exp |
| --- | ---: | ---: |
| MMLU-Pro | 85.0 | 85.0 |
| GPQA-Diamond | 80.7 | 79.9 |
| Humanity's Last Exam | 21.7 | 19.8 |
| LiveCodeBench | 74.9 | 74.1 |
| AIME 2025 | 88.4 | 89.3 |
| HMMT 2025 | 86.1 | 83.6 |
| Codeforces | 2046 | 2121 |
| BrowseComp | 38.5 | 40.1 |
| SWE-bench Verified | 68.4 | 67.8 |
| Terminal-bench | 36.7 | 37.7 |

前七项是推理模式不用工具，后三项是 agentic 工具调用。差异在两个方向上都有，没有系统性偏移。长上下文一侧，AA-LCR 推理模式比 V3.1-Terminus 高 4 分，Fiction.liveBench 多项指标占优；两个模型后训练策略相同，ChatbotArena 的 Elo 接近（2025 年 11 月 10 日取值）。

### 成本

| 口径（每百万 token） | V3.1-Terminus | V3.2-Exp |
| --- | ---: | ---: |
| Prefill @128K，美元 | 约 0.67 | 约 0.19 |
| Decoding @128K，美元 | 约 2.15 | 约 0.26 |
| API 输入，缓存命中，美元 | 0.07 | 0.028 |
| API 输入，缓存未命中，美元 | 0.56 | 0.28 |
| API 输出，美元 | 1.68 | 0.42 |

API 价格自 2025 年 9 月 29 日 10:00 UTC 生效。成本曲线上两条线有交叉：prefill 约在 8K、decoding 约在 4K 之前，DSA 版本略贵于稠密版，收益随长度放大。

### 公平性与归因

论文没有给 DSA 内部组件的消融，indexer 头数、k 的取值、warm-up 步数都是单一配置。「持平」本身就是结论：引入稀疏性没有掉分。成本一侧的归因也干净，同一个模型体只换了注意力。

### 复杂度交叉点：34K 是估算，不是性能承诺

indexer 仍是 O(L²)，而 O(L·k) 只描述 core attention 的稀疏计算，并不代表整个 DSA 的复杂度。按 config 维度（`index_n_heads` 64、`index_head_dim` 128、`num_attention_heads` 128、`kv_lora_rank` 512、`qk_rope_head_dim` 64）估算，indexer 每个 query-key 位置对约需 8,192 次乘加，MLA 稠密 core attention 每个位置对约需 139,264 次（128 头乘 576 打分加 512 聚合），前者约为后者的 1/17，此外还有 FP8 与 BF16 的吞吐差异。但乘上长度就反过来了：128K 时 indexer 扫满 131,072 个位置，约 1.07e9 次乘加；core attention 只读 2048 个位置，约 2.85e8 次，indexer 约为后者的 3.7 倍。按这组 MAC 估算，交叉点约在 34K：更短时 core attention 占大头，更长时 indexer 占大头。这个交叉点是简化的理论估算，不是实测 FLOPs 或端到端延迟；它忽略了投影、top-k、内存访问、kernel launch 等开销。官方 prefill 曲线与此定性一致，V3.2-Exp 的成本仍随 L 线性上升，斜率约为 V3.1-Terminus 的 1/6，并不是一条平线。

DSA 的性能收益不能只看 Core Attention 的 O(L·k)。Indexer 仍需对可见历史位置打分，复杂度仍为 O(L²)；同时，缓存量化、top-k、gather、内存访问与 kernel launch 都会影响端到端延迟。因此，34K 交叉点只能作为当前维度与 MAC 口径下的理论估算，不能直接当作实测性能分界线。

## 7. 工程边界：稀疏选择并非没有代价

DSA 也不省显存。Indexer cache 每层每个 token 额外存 128 个 FP8 值与 1 个 FP32 scale，约 132 B。若按上述 vLLM FP8 MLA cache 布局估算，MLA cache 本身约 656 B/token，因此合计约 788 B/token，Indexer cache 使缓存字节数增加约 20%。这只是特定框架布局下的估算；实际占用还会受量化格式、block padding、对齐与实现方式影响。它省的是计算和读带宽，128K 时 core attention 只读 1.6% 的 latent，缓存容量反而变大。

k 固定为 2048，不随 L 也不随内容变化：128K 时读 1.6%，8K 时读 25%。

DSA 是 retrofit。它从稠密 checkpoint 继续预训练得到，选择信号只来自 KL 对齐损失，主模型损失不回传给 indexer；NSA 那条路线则是从预训练起端到端可训。两者的取舍是：DSA 能装在已有 checkpoint 上，V3.1 到 V3.2 只花了 946B token，NSA 需要从头设计训练。

indexer 的 RoPE 是 non-interleaved 而 MLA 是 interleaved，官方推理 demo 曾把这里写错导致性能下降，2025 年 11 月 17 日的 README 更新修复；张量并行下 indices 必须广播对齐，否则各 rank 选的不是同一组位置。

vLLM day-0 支持，SGLang 提供 H200、MI350 与 NPU 镜像；TileLang 有供研究用的参考 kernel，DeepGEMM 的 PR #200 提供 indexer logit kernel（含 paged 版本），FlashMLA 的 PR #98 提供稀疏注意力 kernel。后续模型里 GLM-5 直接采用 DSA 加 MLA，GLM-5.2 的 IndexShare 让相邻层复用选择结果，摊掉 indexer 的开销；Naive-N0.5-Flash 把 DSA 与 GQA 组合。DeepSeek 自己的 V4 把这条路线演进为先压缩再选择的 CSA。

### 生态与后续演进

vLLM day-0 支持，SGLang 提供 H200、MI350 与 NPU 镜像；TileLang 有供研究用的参考 kernel，DeepGEMM 的 PR #200 提供 indexer logit kernel（含 paged 版本），FlashMLA 的 PR #98 提供稀疏注意力 kernel。后续模型里 GLM-5 直接采用 DSA 加 MLA，GLM-5.2 的 IndexShare 让相邻层复用选择结果，摊掉 indexer 的开销；Naive-N0.5-Flash 把 DSA 与 GQA 组合。DeepSeek 自己的 V4 把这条路线演进为先压缩再选择的 CSA。

## 总结

DSA 的核心价值，是在 MLA 已经压缩 KV 表示的基础上，再引入一个可训练的 Indexer，把注意力从“扫描所有历史位置”变成“先选择、再计算”。但它并没有让所有开销都变成 O(L·k)：Indexer 仍需全前缀打分，额外缓存也会增加显存占用；真正的收益依赖稀疏 kernel 能否把 Top-k 选择转化为更少的 KV 读取与更高效的计算。

理解 DSA 时，建议始终分开看三层：

1. **模型层**：Indexer 学习每个 query 应该关注哪些历史 token；
2. **算子层**：Top-k 索引如何驱动 Sparse Core Attention，以及 Prefill / Decode 的路径差异；
3. **系统层**：Indexer 成本、额外缓存、数据搬运与稀疏 kernel 的效率，最终共同决定端到端收益。

- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models（arXiv:2512.02556）](https://arxiv.org/abs/2512.02556)
- [DeepSeek-V3.2-Exp 仓库与 benchmark 表](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp)
- [官方推理实现 inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py)
- [DeepSeek API 公告：Introducing DeepSeek-V3.2-Exp（2025-09-29）](https://api-docs.deepseek.com/news/news250929)
- [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention（arXiv:2502.11089）](https://arxiv.org/abs/2502.11089)
- [本站：DeepSeek-V3 的 MLA](/2026/11/30/deepseek-v3-mla/)
