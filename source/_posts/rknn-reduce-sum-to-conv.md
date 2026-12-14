---
title: ReduceSum 变 Conv，以及大 K 的 down_proj 会不会被自动切分
date: 2026-11-18 10:10:00
updated: '2026-11-24 00:34:41'
tags:
  - RKNN
  - NPU
  - 图优化
  - 逆向
  - Cython
  - RK3588
  - 性能优化
categories: AI 系统
---

把 `down_proj(4096→1024)` 按输入通道切成 4 个 1024→1024 再求和，RK3588 上 MLP 单帧从 70.6 ms 降到 35.7 ms。这是我 2025 年 7 月在 rknn-toolkit2 的 [issue #400](https://github.com/airockchip/rknn-toolkit2/issues/400) 里手工做的优化，当时留下两个问题：转换器为什么要把图里的 `ReduceSum` 改成 `Conv`，它能不能自己把大 K 的卷积切开。对照 2.3.0、2.3.2、2.5.0 三个正式版，前一个问题的答案是 `dims` 模块里一条 2.3.2 重新启用的编译期规则，多出来的 Transpose 到 2.5.0 才修掉；后一个有两套机制，默认都未必会切。

## 问题：down_proj 只用上 17% 的 MAC

RKNN 是 Rockchip 的 NPU 推理栈：PC 上的 rknn-toolkit2 把模型编译成 `.rknn`，板上的 `librknnrt.so` 按层执行。RK3588 的 NPU 沿输出通道展开算力。vision encoder 的 MLP 里，`up_proj(1024→4096)` 和 `down_proj(4096→1024)` 计算量相同，后者把最短的维度放在输出侧，MacUsage 只有 17.36%，耗时 48,308 µs；前者是 60.77% 和 13,804 µs。

切法是沿 K（输入通道）把 `fc2` 的权重切成 4 块，每块配上对应的那段输入各做一次卷积，再把四路结果相加：

![沿 K 维切分 down_proj：4096 个输入通道切成 4 段，权重 1024×4096 切成 4 个 1024×1024，四路各自卷积（3,119–3,193 µs，MacUsage 65.7–67.2%）后 Concat 再 ReduceSum 相加；fc2 从 48,308 µs 降到四段共 12,640 µs，MLP 单帧 70,669 → 35,798 µs](/images/rknn-rs-conv/k-split.svg)

```py
hidden_states = self.act(self.fc1(hidden_states))
hs_list = hidden_states.split(1024, dim=-1)
dw_list = []
for idx, fc in enumerate(self.fc2s):
    dw_list.append(fc(hs_list[idx]))
hidden_states = torch.sum(torch.stack(dw_list), dim=0)
```

两张层表的总耗时差 34,871 µs，几乎全落在三项上：`fc2` 省 35,668，新增的 Split、Concat、ReduceSum 花 3,841，少一次 Transpose 省 3,056。访存多出的 61% 换来的是 MacUsage 从 17% 升到 66% 上下。

## ReduceSum 被改成了 Conv

### 现象：多出一个 Transpose

导出的 ONNX 里，四路结果是 `concat → reduce_sum`。转换器把 `ReduceSum` 换成权重全 1 的 `Conv`，而卷积只沿通道轴求和，于是先补一个 `Transpose`，把 1×1024×4×1024 转成 1×4×1024×1024，再接 1×4×1×1 的卷积。这个 Transpose 作用在 4 倍大的 concat 张量上，切完的模型反而不如原模型。

绕法是手工编辑 `check3_fused_ops.onnx`，把这一段换回 `reduce_sum` 再导出一遍。`ReduceSum` 照样落成 Conv，但卷积核是 1×1024×4×1，前面没有 Transpose，第一节的 35.7 ms 就是这样得到的。整个 vision encoder 太大，权重不会存进 `check3_fused_ops.onnx`，这条路在完整模型上走不通。

### 规则：dims 模块的 `_p_convert_reduce_sum_to_conv`

规则在 `rknn/api/rules/dims.*.so` 里，自带一份设计文档，2.3.2 与 2.5.0 的内容相同：

> 功能: 目前NPU的ReduceSum是采用CPU的方式实现的, 效率太低, 因此在条件满足的情况下, 可以将其转为Conv来实现
>
> 1. input 的 shape 需要为 4 维；`axes` 长度需为 1，且 `axes[0]` 不能为 0 —— 此时构建一个 weight 全为 1 的 Conv 来等效实现 ReduceSum
> 2. 若 `keepdims == 0`，维度会缩减，但 Conv 输入输出维度一致 —— 因此添加一个 Reshape 的 node
> 3. `convert_reducesum_to_einsum` 也会转到 Conv，但链路太长、效能低，因此重开这条规则，并把前者降到 `hw_rules` 当兜底
> 4. `kernel_shape > 7` 时，通过前后插入 TP 把 axis 移到 channel 轴来支持

2.3.0 的文档没有第 4 条，第 3 条写的是「该规则目前已经被 convert_reducesum_to_einsum 代替」，ReduceSum 走 einsum 那条长链。2.3.2 把它重开成直连规则，多出来的 Transpose 从这一版开始出现。

### 只在编译期生效

规则在 `rknn.build()` 时运行，`dims.so` 不链接任何 rknn 运行库。板上的 `librknnrt.so`（2.5.0）里没有规则和 `disable_rules` 相关的字符串，35 个 `rknn_*` 导出都是执行和内存接口。

要拦它只能在编译期用 `disable_rules`，而且得按这条规则自己的名字关：`convert_reducesum_to_einsum` 只是兜底的长链，关它拦不住。

### 修复：2.5.0 的 `_swap_transpose_reduce`

2.5.0 在 `swap` 模块里加了 `_swap_transpose_reduce`，Transpose 可以和 `ReduceMean`、`ReduceSum` 换位，条件是 `keepdims=1`，换位时按 Transpose 的 perm 改写 `axes`。`_p_convert_reduce_sum_to_conv` 本身没变。

![修复前后对比：4 个 1024→1024 的 Conv 经 Concat 拼成 1×1024×4×1024。2.3.2 在 Concat 之后插入 Transpose 转成 1×4×1024×1024 再接 1×4×1×1 的 Conv；2.5.0 里 Concat 直接接 weights 1×1024×4×1 的 Conv，没有 Transpose](/images/rknn-rs-conv/fix-2.5.0.svg)

| | 2.3.0 | 2.3.2 | 2.5.0 |
| --- | --- | --- | --- |
| PyPI 发布日期 | 2024-11-11 | 2025-04-09 | 2026-10-13 |
| `rules/` 下的 `_p_*` 规则数 | 255 | 274 | 316 |
| `_p_convert_reduce_sum_to_conv` | 已被 einsum 代替 | 重开为直连规则 | 同 2.3.2 |
| `_swap_transpose_reduce` | 无 | 无 | 有 |

2.3.2 和 2.5.0 之间 PyPI 与 GitHub 都没有别的正式版，能解决这个问题的最低版本是 2.5.0。

<details>
<summary>Netron 里的模型图：修复前后</summary>

| 2.3.2（修复前） | 2.5.0（修复后） |
| --- | --- |
| <img src="/images/rknn-rs-conv/mlp-before.png" width="340" alt="修复前：Concat 之后多出一个 Transpose，ReduceSum 变成 weight 1×4×1×1 的 Conv"> | <img src="/images/rknn-rs-conv/mlp-after.png" width="340" alt="修复后：Concat 直接接 Conv(weights 1×1024×4×1)，没有 Transpose"> |
| Concat → Transpose → Conv | Concat → Conv |
| Conv 的 weights 是 1×4×1×1 | Conv 的 weights 是 1×1024×4×1 |
| Transpose 把 1×1024×4×1024 转成 1×4×1024×1024 | 没有 Transpose |

</details>

## 大 K 会不会被自动切分

2025-12-10 有人在 issue 里[回复](https://github.com/airockchip/rknn-toolkit2/issues/400#issuecomment-3635212573)：新版本已经自带这个优化，做在计算图上，思路和手工切分基本一样，但「有时优化了会比不优化还慢」。自动切分是两套互不相干的机制，都在编译期跑：

| | 容量驱动 A | 代价驱动 B |
| --- | --- | --- |
| 位置 | `conv.so` · `_p_tiling_conv_channelin` | `librknnc.so` · `0x19eb660` |
| 触发 | `CI×KW×KH ≥ L`，L 由 MAC 与 bank 算出 | 权重 bank 数超阈值（F2>3 / F3>7 / W1>7 / W2>8） |
| 切几份 | 8 通道粒度累加，每段不超 L | 搜合法切分后比七项代价 |
| 代价模型 | 无 | 七项，含 `split_us` |
| 开关 | 只有 `disable_rules` | `RKNN_FORCE_TILE_NUM=4` |
| 最早出现的正式版 | 2.2.0 已有 | 2.5.0 |

路线 A 绕开的是 `CI*KW*KH < L` 这条硬限制：输入 channel 和 weight 各拆 N 份，做 N 次卷积再相加，有 bias 时只有一个卷积带 bias。`L` 由同模块的 `_judge_filter_limit` 按 `get_Mack` 和 `get_bank_size` 的返回值算出，数值随平台而定。

路线 B 把 `split_us` 单列为一项，切分本身要付代价，所以默认未必会切。`RKNN_FORCE_TILE_NUM` 这个环境变量能强制切分数。

`down_proj` 落成 Conv 是 MatMul → exMatMul → Conv 这条链的结果。`8192` 是 `matmul.so` 里 exMatMul/SDPA 的 channel 上限，和 conv 无关，K=4096 也没碰到它。

## 怎么用

先确认手里的版本带了哪些东西：

```bash
strings -a rknn/api/lib/linux-x86_64/librknnc.so | grep -c RKNN_FORCE_TILE_NUM   # 0 = 没有代价模型
strings -a rknn/api/rules/dims*.so | grep -c _p_convert_reduce_sum_to_conv       # 1 = 有这条改写
```

2.3.2 及更早没有代价模型，`down_proj` 只可能被路线 A 切，切不切取决于 4096 是否超过平台的 `L`。

能升就升到 2.5.0。它会自己进 channel tile，再用七项代价决定 `tiles`；默认未必切，想复现手工 4 路的效果，用 `RKNN_FORCE_TILE_NUM=4` 把切分数钉住。

要确定性收益就手工切。Conv 从 48,308 µs 降到四段共约 12,600 µs，代价是 Split、Concat、ReduceSum 花 3,841 µs，总访存涨 61%。RK3588 上 4 份对应每份 1024 通道，正好是 NPU 一次能吃下的量级。

## RKLLM 怎么处理大 K

RKLLM（1.3.1）不经过 conv，`librkllmrt.so` 用 `dlsym` 调 NPU 的 MatMul API（`rknn_matmul_create`），但同样会拆 K：运行期检查 `K(%d) > limit`，超了就按 `<op>_rkllm_spilt_<i>` 建多个 matmul 句柄。编译器侧有 `_rkllm_spilt_0..2` 三个写死的名字，静态 shape 最多预先拆成 3 段编进命令流。

| | RKNN | RKLLM |
| --- | --- | --- |
| down_proj 的落法 | MatMul → exMatMul → Conv | 保持 GEMM（`rknn_matmul_*`） |
| 大 K 怎么处理 | 编译期 channel tile：bank 限制 + 代价模型 | 按 `K > limit` 建 N 个 split matmul |
| 为什么这样分 | 视觉模型 4D、batch 大，conv 更能吃 CNA | LLM 是 M=1 decode、权重常驻，GEMV 更合适 |

这套做法搬不进 RKNN。运行期的切分能力 RKNN 是有的，`rknn_matmul_*` 就是 `librknnrt` 导出的 API（35 个导出里有 9 个 matmul 相关）；它的编译路径不保留 matmul 形态。`.rknn` 是固定层序列，运行期只执行。matmul API 是有状态的 `create/run`，buffer 自己管、权重预打包、动态 shape、另一套量化口径，迁过来等于加一条并行路径，同时放弃 conv 化换来的 pad、bias、激活融合。

## 参考链接

- issue #400：<https://github.com/airockchip/rknn-toolkit2/issues/400>
- 12-10 那条评论：<https://github.com/airockchip/rknn-toolkit2/issues/400#issuecomment-3635212573>
- release 列表（2.3.2 → 2.5.0）：<https://github.com/airockchip/rknn-toolkit2/releases>
- PyPI 上的各版 wheel：<https://pypi.org/project/rknn-toolkit2/#history>
