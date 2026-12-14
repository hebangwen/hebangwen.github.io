---
title: 在 8 张 H20-3e 上切 Llama-3.1-70B：vLLM 四种并行布局的 KV 账与压测
date: 2026-11-24 22:10:00
updated: '2026-11-24 23:06:36'
tags:
  - vLLM
  - 分布式推理
  - 张量并行
  - 流水线并行
  - 数据并行
  - 性能优化
  - H20
categories:
  - AI 系统
math: true
---

8 张 H20-3e（每卡 140.4 GiB，NV18 双向 900 GB/s）跑 Llama-3.1-70B-Instruct，BF16，服务级 128 并发、输入 2048 token、输出 256 token。同一份权重我只改并行参数测了四遍：TP8 输出 727 token/s，TP4×DP2 757，TP2×DP4 730，TP4×PP2 386。单并发反了过来，TP8 的 TPOT 是 8.9 ms，TP4×DP2 13.5 ms，TP2×DP4 23.2 ms。差距落在三处：每张卡要读多少权重、每张卡能留多少 KV、每一步有几个引擎在算。

## 环境与对照变量

驱动 550 把可用的 CUDA 卡在 12.4，vLLM 只能是 0.19.1。Qwen3.8-Flash-Next 需要更新的 vLLM，没跑起来，模型已从机器上删掉。四组实验都在这一套环境里完成。

| 固定项 | 设置 |
| --- | --- |
| 硬件 | 8 × H20-3e，每卡 140.4 GiB，NVLink 18 链路，双向 900 GB/s |
| 模型 / dtype | Llama-3.1-70B-Instruct，BF16，权重约 131.5 GiB |
| 上下文与显存 | `--max-model-len 8192`，`--gpu-memory-utilization 0.90` |
| 调度上限 | 服务级 128 个并发序列，每引擎 `--max-num-batched-tokens 8192` |
| Prefix Cache | 关闭 |
| 负载 | 随机输入 2048 token，输出固定 256 token |

每次只改并行参数。`--max-num-seqs` 按副本数换算：TP8 与 TP4×PP2 写 128，TP4×DP2 每引擎 64，TP2×DP4 每引擎 32，服务级都是 128。`--max-num-batched-tokens` 也按引擎计，所以单步 token 预算分别是 8K、8K、16K、32K。这一项后面会反复用到。

## 启动前算账

显存预算是 140.4 × 0.90 = 126.36 GiB。减去每卡权重，再减去激活、CUDA Graph 和通信缓冲，剩下的才是 KV。每卡每 token 的 KV 是：

$$
\text{KV} = \frac{L}{PP} \times \max\left(\frac{H\_{kv}}{TP}, 1\right) \times d\_{head} \times 2 \times 2\ \text{bytes}
$$

Llama-3.1-70B 是 80 层、8 个 KV 头、head_dim 128。整个模型每个 token 的 KV 是 320 KiB，TP8 均摊到每卡 40 KiB；TP4×PP2 是 40 层 × 2 头，同样 40 KiB。`max()` 那一项在 TP 超过 8 之后才起作用：每卡至少留一个 KV 头，TP 再大也不减少每卡 KV。

估算只用加减乘除，不需要 GPU：

```py
GPU_GIB, UTIL, OVERHEAD = 140.4, 0.90, 3.0
W = 70.6e9 * 2 / 2**30                 # 权重总量 131.5 GiB
LAY = {"TP8": (8, 1, 1), "TP4×PP2": (4, 2, 1),
       "TP4×DP2": (4, 1, 2)}           # 名称: (TP, PP, DP)
for name, (tp, pp, dp) in LAY.items():
    w = W / (tp * pp)                            # 每卡权重
    heads = max(8 // tp, 1)                      # 每卡 KV 头
    kv = (80 // pp) * heads * 128 * 2 * 2        # 字节/token/卡
    budget = (GPU_GIB * UTIL - w - OVERHEAD) * 2**30
    pool = int(budget / kv)
    print(f"{name:<9} {w:>5.1f} GiB {kv // 1024:>3} KiB  "
          f"{dp} 池 × {pool:,} = {pool * dp:,}")
```

```txt
TP8        16.4 GiB  40 KiB  1 池 × 2,802,900 = 2,802,900
TP4×PP2    16.4 GiB  40 KiB  1 池 × 2,802,900 = 2,802,900
TP4×DP2    32.9 GiB  80 KiB  2 池 × 1,185,995 = 2,371,990
```

TP8 和 TP4×PP2 的容量完全相同。两者都把整份权重和每个 token 的 KV 平摊到 8 张卡上，TP8 是 1 头 × 80 层，PP2 是 2 头 × 40 层，乘出来都是 40 KiB。差别在速度，不在容量。

TP4×DP2 的总容量少一截。每个副本只用 4 张卡存一整份权重，每卡多占 16.43 GiB，留给 KV 的空间相应变小，每 token 的 KV 又翻倍到 80 KiB。两个池也意味着一个请求只能用所在副本的那一个池，单请求的最长上下文由每池的 119 万 token 决定，不是合计的 239 万。

## 启动后核对

服务加载完，从日志里找三行：

| 日志 | 用来核对什么 |
| --- | --- |
| `Model loading took X GiB memory and Y seconds` | 这张卡的权重，对照估算的每卡权重 |
| `Available KV cache memory: X GiB` | 这张卡实际留给 KV 的空间 |
| `GPU KV cache size: N tokens, Maximum concurrency for 8,192 tokens per request: Mx` | 这个引擎能放多少 token，以及能同时装下几个满长度请求 |

最后一行的并发倍数就是 KV 池 token 数除以 `--max-model-len`。DP 组有两个或四个 EngineCore，日志会打印多行，加总才是服务级容量。

| 布局 | 每卡权重（Model loading took） | 服务级 KV token（GPU KV cache size） | 满长并发 |
| --- | --- | --- | --- |
| TP8 | 16.46 GiB（42.62 s） | 2,782,640 | 339.68x |
| TP4×PP2 | 16.46 GiB（10.86 s） | 2,823,248 | 344.63x |
| TP4×DP2 | 32.89 GiB（20.00 s） | 1,199,280 × 2 = 2,398,560 | 146.40x × 2 = 292.80x |
| TP2×DP4 | 65.74 GiB（28.48 s） | 381,664×2 + 383,344 + 383,296 = 1,529,968 | 四池合计 186.8x |

TP8 的估算 2,802,900 与日志 2,782,640 差 0.7%，3.0 GiB 的 overhead 假设基本成立。用实测值反推，三组的激活与运行时开销分别是 3.43、1.43、1.97 GiB。TP2×DP4 没有单独记录 `Available KV cache memory` 这一行，按总预算减权重还剩约 60.6 GiB，由 KV 池和激活共用；四个池按 160 KiB/token 算约 58.5 GiB，对得上。

![四种布局的单卡显存切分与服务级 KV 池：TP8 每卡 16.46 GiB 权重、3.43 GiB 激活、106.47 GiB KV，服务级 2,782,640 token；TP4×PP2 权重相同、激活降到 1.43 GiB、KV 108.47 GiB、2,823,248 token；TP4×DP2 每卡权重 32.89 GiB、激活 1.97 GiB、KV 91.50 GiB，两个池合计 2,398,560 token；TP2×DP4 每卡权重 65.74 GiB，四个小池合计 1,529,968 token](/images/vllm-dist/mem-layout.svg)

激活开销随 TP 变化，方向不太直观。TP8 的 3.43 GiB 比 TP4×DP2 的 1.97 GiB 多出 1.46 GiB，多出来的部分主要是 8 卡全环 AllReduce 的通信缓冲，环越大缓冲越多。TP4×PP2 只有 1.43 GiB，因为每卡只跑 40 层，激活和 CUDA Graph 覆盖的空间都减半。TP 的通信半径只能落在 NVLink 里，一出机器，缓冲和延迟都会变。

`nvidia-smi` 在这一步帮不上忙。vLLM 启动时就按 0.90 把 KV 空间预分配好，四组的 `memory.used` 都接近总显存的 90%，看不出权重和 KV 各占多少。它的用处是确认 8 张卡都在跑。

## 压测

每组顺序启动、压完按 Ctrl+C、确认显存释放，再起下一组。压测用 `vllm bench serve` 扫 1、16、64、128 四档并发：

```bash
LABEL=tp8   # 换服务后改为 tp4pp2 / tp4dp2 / tp2dp4
for C in 1 16 64 128; do
  N=$(( C * 8 > 64 ? C * 8 : 64 ))
  vllm bench serve \
    --backend openai --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --model llama70b --tokenizer "$MODEL" \
    --dataset-name random --random-input-len 2048 --random-output-len 256 \
    --num-prompts "$N" --num-warmups 8 --max-concurrency "$C" \
    --request-rate inf --temperature 0 --ignore-eos --seed 42 \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99 \
    --metadata layout="$LABEL" gpus=8 \
    --save-result --result-dir results --result-filename "${LABEL}-c${C}.json"
done
```

`--request-rate inf` 让请求一完成就补上下一个，测的是给定并发下的稳态延迟。`--ignore-eos` 保证每个请求都生成满 256 个 token，四组工作量相同。`--seed 42` 让四组拿到同一批随机 prompt。C=128 正好等于服务级上限，再往上加只会让请求在服务端排队。

压测期间另开终端抓 `/metrics`，记下 `num_preemptions_total` 的差值。四组、四档并发，差值全是 0，说明没有请求因为 KV 不够被抢占重算，延迟数据是干净的。

## 结果

| layout | conc | ok/fail | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | out tok/s | tok/s/GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP8 | 1 | 64/0 | 323 | 326 | 8.9 | 8.9 | 99 | 12 |
| TP8 | 16 | 128/0 | 2,951 | 4,743 | 18.1 | 28.1 | 544 | 68 |
| TP8 | 64 | 512/0 | 4,633 | 17,769 | 72.7 | 89.7 | 703 | 88 |
| TP8 | 128 | 1024/0 | 3,499 | 35,158 | 161.8 | 171.6 | 727 | 91 |
| TP4×PP2 | 1 | 64/0 | 585 | 589 | 13.7 | 13.7 | 63 | 8 |
| TP4×PP2 | 16 | 128/0 | 3,344 | 8,884 | 38.2 | 49.0 | 312 | 39 |
| TP4×PP2 | 64 | 512/0 | 6,649 | 33,736 | 140.6 | 166.1 | 380 | 48 |
| TP4×PP2 | 128 | 1024/0 | 6,682 | 67,001 | 304.5 | 323.7 | 386 | 48 |
| TP4×DP2 | 1 | 64/0 | 586 | 594 | 13.5 | 13.5 | 63 | 8 |
| TP4×DP2 | 16 | 128/0 | 1,174 | 4,488 | 26.3 | 34.9 | 486 | 61 |
| TP4×DP2 | 64 | 512/0 | 2,854 | 17,696 | 71.4 | 114.7 | 709 | 89 |
| TP4×DP2 | 128 | 1024/0 | 6,613 | 33,799 | 144.8 | 165.3 | 757 | 95 |
| TP2×DP4 | 1 | 64/0 | 1,089 | 1,093 | 23.2 | 23.3 | 37 | 5 |
| TP2×DP4 | 16 | 128/0 | 1,159 | 5,385 | 36.4 | 55.2 | 359 | 45 |
| TP2×DP4 | 64 | 512/0 | 1,432 | 17,116 | 84.2 | 138.2 | 643 | 80 |
| TP2×DP4 | 128 | 1024/0 | 9,701 | 34,017 | 134.2 | 164.3 | 730 | 91 |

延迟单位 ms，`out tok/s` 是输出吞吐。

![四种布局的吞吐与延迟曲线：C=64 之后 TP8 与 TP4×DP2 的吞吐贴在一起，128 并发时 757 对 727，TP4×PP2 停在 386；TTFT p50 在 16/64 并发下 DP 组明显更低（1.17s、2.85s 对 2.95s、4.63s），128 并发下 TP8 反超（3.50s 对 6.61s）；TPOT p50 在单并发从 8.9 ms 排到 23.2 ms，128 并发时四组收在 134 到 305 ms](/images/vllm-dist/bench-scaling.svg)

## 单并发：每卡权重决定 TPOT

C=1 的 TPOT p50 是 8.9（TP8）、13.7（TP4×PP2）、13.5（TP4×DP2）、23.2（TP2×DP4）ms。decode 每生成一个 token，要把本卡上的权重完整读一遍；batch=1 时算力闲着，TPOT 基本跟着每卡权重走：16.46、16.46、32.89、65.74 GiB。

23.2 除以 8.9 是 2.6，比权重比的 4 小。每次 decode 还要读 KV、做 AllReduce、走一遍调度，这些固定开销不随权重变薄而消失，在 TP8 里占的比例更大，把差距压了下来。

TTFT 在同一档也按卡数排开：TP8 323 ms，两个 TP4 组 585 和 586 ms。prefill 只有一次前向，8 卡对 4 卡，接近两倍。

TP4×PP2 的 585 ms 和 13.7 ms 与 TP4×DP2 几乎一样。单并发时流水线里只有一个请求，两段只能轮流跑，同一时刻只有一段在算，等价于 4 卡，还要多付一次 micro-batch 的填充。

## 高并发：算力与通信

H20-3e 的 BF16 算力是 148 TFLOPs，HBM 带宽 4 TB/s，两者相除得到拐点 37。每个副本的 batch 越过 37 之后，每步的时间由算力而不是权重读取决定。

TP8 在 C=64 时 batch 就到 64，越过拐点。TP4×DP2 的两个副本各 32，刚好卡在拐点下方，所以 C=64 两组打平（703 对 709），C=128 时每副本 64，TP4×DP2 反超到 757 对 727。

反超的差额来自 AllReduce。Ring AllReduce 每卡搬的字节数是：

$$
V = S \times 2 \times \frac{TP-1}{TP}
$$

TP8 每卡搬 1.75 份激活，TP4 搬 1.5 份；TP 小，环也短，单卡平均 P2P 带宽还能再高一点。同一份计算量下，TP4 的通信更便宜。

DP2 另有一份收益：两个 EngineCore 每步各算 8192 token，合计 16K，TP8 只有一个引擎，一步 8K。单步能处理的输入 token 因此翻倍，这一点在下一节的 TTFT 里看得更清楚。

## PP2：两段流水线的代价

TP4×PP2 在四档并发下都没赢过，C=1 是 63 token/s，C=128 也只有 386。稳态下两段各自处理不同的 micro-batch，每个 micro-batch 都要流经两段，等于把权重读了两遍；同样的 token 数，权重读取是 TP8 的两倍。

386 与单个 TP4 副本的 378（757 ÷ 2）基本相同。8 张卡按 PP2 组起来，吞吐等于一个 4 卡副本，另外 4 张卡的工作被权重重读抵掉了。TTFT p99 67.0 s、TPOT p99 323.7 ms 也是四组里最差的。

代价在所有并发下都在：C=16 是 312 对 544，C=64 是 380 对 703，C=128 是 386 对 727，比例稳定在 53% 到 57%。

## TTFT 的三种情形

### 队尾请求决定 p99

请求一次性投满队列，p99 那个请求排在队列最深处，前面压着几十个请求，要等它们把 prefill 和 256 个输出 token 跑完才轮到自己。prefill 里 attention 占比低，主要吃算力，p99 随并发近似线性：TP8 从 C=16 的 4.7 s 涨到 C=64 的 17.8 s、C=128 的 35.2 s。TP4×DP2 的 33.8 s 略低，AllReduce 通信量少一点。

### 混合批次下的 p50

C=16 和 C=64 的 p50 落在混合批次：prefill 和已有请求的 decode 拼在同一步里，新请求的首 token 只要等一个 prefill 时间片。DP2 有两个引擎、单步 16K token，队列消化得更快，C=16 是 1.17 s 对 2.95 s，C=64 是 2.85 s 对 4.63 s。TP2×DP4 四个引擎，这两档更低，分别是 1.16 s 和 1.43 s。

### 128 并发的波次同步

C=128 正好打满服务级上限。TP8 一个引擎接住全部 128 个请求，排在一个队列里依次 prefill，p50 是 3.50 s。DP2 每个副本只能接 64 个，副本之间不保证同步，同一时刻到达的请求里有一部分要等下一轮 prefill，p50 升到 6.61 s。TP2×DP4 每副本 32 个，波次更碎，9.70 s。

p99 和 p50 拉得很开，因为两者对应队列的两个位置。p50 落在队列前半段，只等几个 prefill 时间片；p99 落在队尾，等的是前面几十个请求把 prefill 和完整输出跑完。

## 怎么选

单请求延迟敏感就上大 TP。TP8 的 8.9 ms TPOT 只有 TP4 组的 66%、TP2 组的 38%，代价是每卡要留 3.43 GiB 给通信缓冲。

要高并发吞吐就取能装下的最小 TP 再叠 DP。TP4×DP2 在 128 并发是 757 token/s、每卡 95，比 TP8 高 4%。前提是单请求上下文放得进一个池（本例每池 119 万 token），长上下文负载下 DP 会先触发抢占。

单机内不要用 PP。它在四档并发下都只有 TP8 的一半上下，8 张卡只跑出一个 4 卡副本的量。

TP2×DP4 是极限换吞吐的选项：每卡权重 65.74 GiB，四个池合计只有 TP8 的 55%，要等并发堆到每个副本都接近拐点才追平。本次 128 并发刚好够，它的 TPOT p50 134.2 ms 是四组最低。

结论要带上负载写。「128 并发、输入 2048、输出 256 时 TP4×DP2 吞吐更高」是一条能复测的结论；「DP 比 TP 好」换成长上下文或者低并发就不成立。

## 参考链接

- 原文教程：[6.6 vLLM 分布式部署实战](https://caomaolufei.github.io/AIInfraGuide/guides/%E6%A8%A1%E5%9D%97%E5%9B%9B-%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96/%E7%AC%AC6%E7%AB%A0-%E5%88%86%E5%B8%83%E5%BC%8F%E6%8E%A8%E7%90%86/66-vllm%E5%88%86%E5%B8%83%E5%BC%8F%E9%83%A8%E7%BD%B2%E5%AE%9E%E6%88%98/)
