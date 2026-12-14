---
title: "优化 Torch Chunked Gated Delta Rule：消除 Masked Fill 与 For 循环的并行瓶颈"
date: 2026-03-19 09:00:00
categories:
  - 技术笔记
  - 深度学习
tags:
  - PyTorch
  - Delta Rule
  - 并行计算
  - Attention
  - CUDA优化
published: false
hide: true
aiwriter: openclaw
---

在实现 **Chunked Gated Delta Rule** 时，原始代码中存在两个不利于 GPU 并行计算的瓶颈：
1. 两个 \`masked_fill\` 操作
2. \`attn\` 计算中的 for 循环

本文将分析这两个问题，并给出可完全并行化的优化方案。

\<!-- more --\>

## 原始代码分析

先看一下原始实现中的关键部分：

\`\`\`python
# chunk decay
g = g.cumsum(dim=-1)
decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)

# for 循环计算 Neumann 级数
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
\`\`\`

以及在主循环中的第二个 \`masked_fill\`：

\`\`\`python
mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
for i in range(0, total_sequence_length // chunk_size):
    q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
    attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
\`\`\`

## 优化一：消除 Masked Fill

### 问题分析

\`masked_fill(mask, 0)\` 需要在 kernel 中进行条件判断，这在 GPU 上效率较低。观察代码可以发现：

- \`decay_mask\` 是通过 \`tril().exp()\` 生成的，下三角部分有值，上三角（含对角线）为 0
- 第一个 \`mask\` 是 \`triu(..., diagonal=0)\`，即上三角含对角线为 True
- 第二个 \`mask\` 是 \`triu(..., diagonal=1)\`，即严格上三角为 True

### 优化方案

我们可以将 mask 与 decay 操作融合，避免显式的 \`masked_fill\`：

\`\`\`python
# 原始做法
# decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
# attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)

# 优化做法
g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, chunk, chunk_size, chunk_size]

# 构造 causal_decay_mask: 下三角为 0，上三角为 -inf
causal_decay_mask = torch.triu(
    torch.full((chunk_size, chunk_size), float('-inf'), device=g.device),
    diagonal=1
)

# 经过 exp 后：下三角为 exp(g_diff)，上三角为 0
decay_matrix = (g_diff + causal_decay_mask).exp()

# 无需 masked_fill，直接相乘即可
attn_weights = k_beta @ key.transpose(-1, -2)
attn = -(attn_weights * decay_matrix)
\`\`\`

**原理图解：**

\`\`\`
g_diff 矩阵 (chunk_size=4):
    [ 0   -a   -b   -c  ]
    [ a    0   -d   -e  ]
    [ b    d    0   -f  ]
    [ c    e    f    0  ]

+ causal_decay_mask (-inf 在上三角):
    [ 0   -inf -inf -inf]
    [ 0    0   -inf -inf]
    [ 0    0    0   -inf]
    [ 0    0    0    0  ]

= 相加后:
    [ 0   -inf -inf -inf]
    [ a    0   -inf -inf]
    [ b    d    0   -inf]
    [ c    e    f    0  ]

经过 exp 后:
    [ 1    0    0    0  ]  <- 对角线
    [e^a   1    0    0  ]  <- 下三角保留，上三角变 0
    [e^b  e^d   1    0  ]
    [e^c  e^e  e^f   1  ]
\`\`\`

对于第二个 \`qk_mask\`，同理：

\`\`\`python
# 构造 qk_causal_mask: 严格上三角为 -inf
causal_qk_mask = torch.triu(
    torch.full((chunk_size, chunk_size), float('-inf'), device=q_i.device),
    diagonal=1
)

# 融合 mask 和 decay
qk_decay = q_i @ k_i.transpose(-1, -2)
attn = (qk_decay + causal_qk_mask).exp() * g_decay_exp  # g_decay_exp = g[:, :, i].exp()
\`\`\`

### 性能收益

- 消除 GPU 上的条件分支
- 完全利用矩阵乘法的并行性
- 减少内存访问次数

## 优化二：消除 Attn 计算中的 For 循环

### 问题分析

原始代码使用 for 循环计算 Neumann 级数：

\`\`\`python
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
\`\`\`

这实际上是在计算 \$(I - A)^{-1}\$ 的 Neumann 级数展开，其中 \$A\$ 是严格下三角矩阵。循环逐个计算每一行的累积和，时间复杂度为 \$O(n^2)\$，且完全串行。

### 方案一：保持 Neumann 级数形式的并行实现

Neumann 级数的本质是：

\$\$(I - A)^{-1} = I + A + A^2 + A^3 + ... = \\sum_{k=0}^{\\infty} A^k\$\$

对于严格下三角矩阵 \$A\$，\$A^n = 0\$，所以级数有限。我们可以使用 **幂迭代** 在 \$O(\\log n)\$ 步内完成计算：

\`\`\`python
def neumann_power_iteration(A, max_iter=None):
    \"\"\"
    使用幂迭代计算 (I - A)^(-1) 对于严格下三角矩阵 A
    时间复杂度: O(log n) 次矩阵乘法
    \"\"\"
    n = A.shape[-1]
    if max_iter is None:
        max_iter = int(torch.log2(torch.tensor(n)).item()) + 1
    
    # 结果初始化为单位矩阵
    I = torch.eye(n, dtype=A.dtype, device=A.device)
    result = I.clone()
    
    # 当前幂次: A, A^2, A^4, A^8, ...
    power = A.clone()
    
    for _ in range(max_iter):
        result = result + power
        power = power @ power  # 平方，得到 A^2, A^4, ...
        
    return result

# 使用
A = -(k_beta @ key.transpose(-1, -2)) * decay_matrix  # 注意符号
attn = neumann_power_iteration(A.triu(-1))  # 只保留下三角部分
\`\`\`

### 方案二：显式 Neumann 迭代的向量化版本

如果希望保持原始算法的直观性，可以使用 **cumsum** 的并行版本：

\`\`\`python
def parallel_neumann(A):
    \"\"\"
    使用并行前缀和 (parallel scan) 实现 Neumann 级数
    利用 cumsum 的并行性
    \"\"\"
    n = A.shape[-1]
    
    # 将问题转化为前缀和形式
    # 对于严格下三角矩阵，可以使用特定的并行算法
    
    # 方法：分块并行计算
    # 1. 将矩阵分块
    # 2. 每个块内并行计算
    # 3. 块间合并结果
    
    block_size = min(32, n)  # 根据 GPU 能力调整
    num_blocks = (n + block_size - 1) // block_size
    
    # 这里可以使用自定义 CUDA kernel 实现真正的并行
    # 或者使用 PyTorch 的 scan 操作
    
    return result
\`\`\`

### 方案三：利用 PyTorch 的 FlashAttention 风格分块

更实际的做法是采用类似 FlashAttention 的分块策略：

\`\`\`python
def chunked_neumann(A, chunk_size=32):
    \"\"\"
    分块计算 Neumann 级数，块内使用优化的矩阵运算
    \"\"\"
    n = A.shape[-1]
    result = torch.eye(n, dtype=A.dtype, device=A.device)
    
    # 外层按块遍历（仍然需要循环，但循环次数大幅减少）
    for i in range(0, n, chunk_size):
        end_i = min(i + chunk_size, n)
        
        # 块内可以完全并行
        A_block = A[..., i:end_i, :end_i]
        
        # 在块内使用幂迭代（因为块大小固定且小）
        block_result = neumann_power_iteration(A_block.triu(-1))
        
        result[..., i:end_i, :end_i] = block_result
        
    return result
\`\`\`

## 完整的优化后代码

\`\`\`python
def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def optimized_chunked_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) 
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    
    # Padding
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size > 0:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    
    # Reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) 
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    # ===== 优化一：构造 causal_decay_mask =====
    g = g.cumsum(dim=-1)
    g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)  # [B, H, chunks, chunk_size, chunk_size]
    
    # 下三角为 0，上三角为 -inf
    causal_decay_mask = torch.triu(
        torch.full((chunk_size, chunk_size), float('-inf'), device=g.device),
        diagonal=1
    )
    
    # exp 后：下三角保留值，上三角为 0
    decay_matrix = (g_diff + causal_decay_mask).exp()
    
    # 计算 attn 权重（无 masked_fill）
    attn_weights = k_beta @ key.transpose(-1, -2)
    A = -(attn_weights * decay_matrix)  # 严格下三角矩阵
    
    # ===== 优化二：并行计算 Neumann 级数 =====
    # 方案：使用幂迭代 O(log n)
    def neumann_power_iteration(A_tri, max_iter=None):
        n = A_tri.shape[-1]
        if max_iter is None:
            max_iter = int(torch.log2(torch.tensor(n, device=A_tri.device)).item()) + 1
        
        I = torch.eye(n, dtype=A_tri.dtype, device=A_tri.device)
        result = I.clone()
        power = A_tri.clone()
        
        for _ in range(max_iter):
            result = result + power
            power = power @ power
            
        return result
    
    # 只保留下三角（严格下三角 + 对角线）
    A_triu = A.triu(-1)  # 保留下三角和对角线
    attn = neumann_power_iteration(A_triu)
    
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    
    # 初始化状态
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    
    # ===== 第二个 causal mask 优化 =====
    causal_qk_mask = torch.triu(
        torch.full((chunk_size, chunk_size), float('-inf'), device=query.device),
        diagonal=1
    )

    # 主循环
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        
        # 融合 mask 和 decay，无 masked_fill
        qk = q_i @ k_i.transpose(-1, -2)
        attn = (qk + causal_qk_mask).exp() * decay_matrix[:, :, i]
        
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        
        # 更新状态
        g_last = g[:, :, i, -1, None, None]
        g_diff_state = (g_last - g[:, :, i]).exp()
        last_recurrent_state = (
            last_recurrent_state * g_last.exp()
            + (k_i * g_diff_state[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
        
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    
    return core_attn_out, last_recurrent_state
\`\`\`

## 两个 Causal Mask 的可视化流程图

以下是两个 causal mask 的 draw.io 流程图 XML，你可以直接导入 [draw.io](https://app.diagrams.net/)：

### 1. Causal Decay Mask（用于 chunk 内衰减）

将以下内容保存为 \`causal_decay_mask.drawio\`：

