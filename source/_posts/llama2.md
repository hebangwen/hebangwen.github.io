---
title: llama2 
date: 2024-03-13 12:48:07
updated: '2024-11-22 22:13:18'
tags: [Transformer, LLaMa2]
math: true
---


# LLaMa2

## Transformer Introduction

### Architecture

transformer 最主要的结构就是这张图：

![Untitled.png](https://s2.loli.net/2024/03/13/WGRdjHr4MIOBKka.png)

![Untitled 1.png](https://s2.loli.net/2024/03/13/KTXk7hmc9RPtYeA.png)

在纯 Encoder 或者纯 Decoder 的架构中，会变成只有左边的 transformer block 的结构，但是区别在于 Multi-Head Attention 是否存在 mask。Encoder-only 架构为了获取每一个 token 的完整上下文，因此没有对应的 mask；Decoder-only 架构为了让每一个 token 只能注意到它前面的 token，因此会存在一个从前往后的 mask，即生成的 $QK^T$ 矩阵（shape 为 $n_{tokens} \times n_{tokens}$）是一个下三角阵。

![llama2 的 QK^T 矩阵注意力输出，Decoder 架构，因此是一个下三角阵](https://s2.loli.net/2024/03/13/nXlmTSpWOjqhMaK.png)

llama2 的 QK^T 矩阵注意力输出，Decoder 架构，因此是一个下三角阵

### Encoder-Decoder

[Transformer-based Encoder-Decoder Models](https://huggingface.co/blog/encoder-decoder)

Transformer 是 Encoder-Decoder 结构的一种，这是为了解决在 NLP 中输入和输出长度不相同的问题，包括总结文本、生成新的文本。此前的 GRU 存在几个问题：1、Encoder 过长，会遗忘输入信息；2、Encoder 无法并行。（注意：Decoder 也无法并行，但是这是能够接受的，因为不知道输出的长度，因此只能每次输出一个 token）

为了一次 Encoder 推理捕获到全部的输入信息，transformer 将输入拼接起来，使用矩阵乘获取每个 token 之间的关系，然后通过 softmax 层变为系数矩阵，与输出的 V 矩阵相乘，得到了自注意力的输出。（为啥之前的 GRU 没有想到把所有的数据拼接，一次推理就能更新到最后的隐藏层的输出）

虽然预测推理时 Decoder 不能并行，但是训练时由于输出长度是已知的，所以使用了 Masked MHA 来进行并行化的训练。

输入和输出的 shape：$(N, \ N_{heads}, \ T, \ N_{embedding-size})$，$T$ 表示 time step，即输入 token 的数量；在 GPT 中，$T$ 随着输出不断变长。

注意：无论是 Encoder 还是 Decoder，它们输出的长度都是跟输入的长度是一样长的；在 Bert 中，输入是 masked sentence，输出是 reverse masked sentence，即对于被 mask 的单词的预测；在 GPT 中，它是一个生成任务，因此是通过不断地将输出拼接到输入中直到 token 为 EOS（End-Of-Sentence），由于输出和输入等长，因此输入是 $(BOS, x_1,x_2, \dots, x_{n-1})$，输出是 $(x_1,x_2,\cdots,x_n)$，最后一个 tensor 为当前输出的 token 的 embedding，通过 de-embedding 和 argmax 即可得到输出 token 的 id。

### GPT

GPT 是 Decoder-only 的架构，用于生成式任务。如果我们没有任何的输入和 Prompt，那么第一个 token 为 BOS（Begin-Of-Sentence）。

在 PyTorch 中，由于支持变长输入，所以输入的生成应该是如下形式：

1. BPE 序列化 Prompt 成 Embedding，与 Positional Encoding 相加，得到初始输入
    1. 如果没有 prompt，使用 BOS
2. 每次输入得到相同长度的输出，取最后一个 step 的 tensor 为输出 token 的 embedding

## Llama2.c

### LLama2

[](https://github.com/facebookresearch/llama/blob/main/llama/model.py)

![llama2 对于 prompt 的处理](https://s2.loli.net/2024/03/13/RHgxY4FyuzshkZj.png)

llama2 对于 prompt 的处理

llama2 保持 transformer 架构的基本模式，即通过堆叠 tranformer block 来使得模型变深；与 CV 模型不同的是，CV 模型由于卷积模块的增加，feature map 会缩小，通道数会增加，因此不同 size 和 channel 的 block 不相同；但是 transformer block 是完全相同的，同一个类型的 block 从头用到尾，这也是输入和输出 shape 相同的原因。

![Untitled 4.png](https://s2.loli.net/2024/03/13/bPtGswMhyzO1Bca.png)

llama2 的 transformer block 如下：

<!-- <div class="mxgraph" style="max-width:100%;border:1px solid transparent;" data-mxgraph="{&quot;highlight&quot;:&quot;#0000ff&quot;,&quot;nav&quot;:true,&quot;resize&quot;:true,&quot;toolbar&quot;:&quot;zoom layers tags lightbox&quot;,&quot;edit&quot;:&quot;_blank&quot;,&quot;xml&quot;:&quot;&lt;mxfile&gt;&lt;diagram name=\&quot;Page-1\&quot; id=\&quot;IZTuIewHX-2reReE1Nqf\&quot;&gt;&lt;mxGraphModel dx=\&quot;1276\&quot; dy=\&quot;1163\&quot; grid=\&quot;0\&quot; gridSize=\&quot;10\&quot; guides=\&quot;1\&quot; tooltips=\&quot;1\&quot; connect=\&quot;1\&quot; arrows=\&quot;1\&quot; fold=\&quot;1\&quot; page=\&quot;0\&quot; pageScale=\&quot;1\&quot; pageWidth=\&quot;850\&quot; pageHeight=\&quot;1100\&quot; background=\&quot;none\&quot; math=\&quot;0\&quot; shadow=\&quot;0\&quot;&gt;&lt;root&gt;&lt;mxCell id=\&quot;0\&quot;/&gt;&lt;mxCell id=\&quot;1\&quot; parent=\&quot;0\&quot;/&gt;&lt;mxCell id=\&quot;22\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;2\&quot; target=\&quot;21\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;2\&quot; value=\&quot;Masked Multi-Head Attention\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-101\&quot; y=\&quot;297\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;14\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;5\&quot; target=\&quot;32\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;5\&quot; value=\&quot;RMSNorm\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-99\&quot; y=\&quot;440\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;12\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=0;exitDx=0;exitDy=0;entryX=0;entryY=0;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;6\&quot; target=\&quot;10\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;13\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=1;exitY=1;exitDx=0;exitDy=0;entryX=0;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;6\&quot; target=\&quot;8\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;&lt;mxPoint x=\&quot;89.00000000000011\&quot; y=\&quot;197\&quot; as=\&quot;targetPoint\&quot;/&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;17\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;6\&quot; target=\&quot;26\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;&lt;mxPoint x=\&quot;-21\&quot; y=\&quot;90\&quot; as=\&quot;targetPoint\&quot;/&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;6\&quot; value=\&quot;FFN\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-101\&quot; y=\&quot;109\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;8\&quot; value=\&quot;SwiGeLU\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;91\&quot; y=\&quot;129.5\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;10\&quot; value=\&quot;MatMul\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;91\&quot; y=\&quot;88.5\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;19\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;18\&quot; target=\&quot;5\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;35\&quot; style=\&quot;edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;18\&quot; target=\&quot;21\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;&lt;Array as=\&quot;points\&quot;&gt;&lt;mxPoint x=\&quot;-19\&quot; y=\&quot;507\&quot;/&gt;&lt;mxPoint x=\&quot;-122\&quot; y=\&quot;507\&quot;/&gt;&lt;mxPoint x=\&quot;-122\&quot; y=\&quot;256\&quot;/&gt;&lt;/Array&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;18\&quot; value=\&quot;X\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;fillColor=#ffe6cc;strokeColor=#d79b00;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-47.5\&quot; y=\&quot;520\&quot; width=\&quot;57\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;25\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;20\&quot; target=\&quot;6\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;20\&quot; value=\&quot;RMSNorm\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-101\&quot; y=\&quot;173\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;24\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;21\&quot; target=\&quot;20\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;31\&quot; style=\&quot;edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;21\&quot; target=\&quot;26\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;&lt;Array as=\&quot;points\&quot;&gt;&lt;mxPoint x=\&quot;-21\&quot; y=\&quot;233\&quot;/&gt;&lt;mxPoint x=\&quot;-122\&quot; y=\&quot;233\&quot;/&gt;&lt;mxPoint x=\&quot;-122\&quot; y=\&quot;72\&quot;/&gt;&lt;/Array&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;21\&quot; value=\&quot;+\&quot; style=\&quot;ellipse;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-33.5\&quot; y=\&quot;243\&quot; width=\&quot;25\&quot; height=\&quot;25\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;29\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;entryX=0.5;entryY=1;entryDx=0;entryDy=0;\&quot; parent=\&quot;1\&quot; source=\&quot;26\&quot; target=\&quot;30\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;&gt;&lt;mxPoint x=\&quot;-20.850753495127947\&quot; y=\&quot;22.790911721539715\&quot; as=\&quot;targetPoint\&quot;/&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;26\&quot; value=\&quot;+\&quot; style=\&quot;ellipse;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-33.5\&quot; y=\&quot;60\&quot; width=\&quot;25\&quot; height=\&quot;25\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;30\&quot; value=\&quot;Y\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;fillColor=#ffe6cc;strokeColor=#d79b00;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-49.5\&quot; y=\&quot;-11\&quot; width=\&quot;57\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;33\&quot; style=\&quot;edgeStyle=none;curved=1;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=1;entryDx=0;entryDy=0;endArrow=open;startSize=14;endSize=14;sourcePerimeterSpacing=8;targetPerimeterSpacing=8;\&quot; parent=\&quot;1\&quot; source=\&quot;32\&quot; target=\&quot;2\&quot; edge=\&quot;1\&quot;&gt;&lt;mxGeometry relative=\&quot;1\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;mxCell id=\&quot;32\&quot; value=\&quot;Rotary Positional Encoding\&quot; style=\&quot;rounded=0;whiteSpace=wrap;html=1;\&quot; parent=\&quot;1\&quot; vertex=\&quot;1\&quot;&gt;&lt;mxGeometry x=\&quot;-99\&quot; y=\&quot;368\&quot; width=\&quot;160\&quot; height=\&quot;41\&quot; as=\&quot;geometry\&quot;/&gt;&lt;/mxCell&gt;&lt;/root&gt;&lt;/mxGraphModel&gt;&lt;/diagram&gt;&lt;/mxfile&gt;&quot;}"></div>
<script type="text/javascript" src="https://viewer.diagrams.net/js/viewer-static.min.js"></script> -->

由于 transformer 都是这种结构堆叠而成，因此许多推理框架都把结构硬编码放到代码中，包括下面的 LLama2.c。原始的 transformer 中间没有 Rotary Positional Encoding，这是 2021 年的 RoFormer 提出的，具体可参考 **[Transformer升级之路：2、博采众长的旋转式位置编码](https://kexue.fm/archives/8265)** 。

### llama2.c

[https://github.com/karpathy/llama2.c](https://github.com/karpathy/llama2.c)

llama2.c 根据上面的 llama2 的 transformer 的结构搭建了一个 transformer 的推理框架。主要介绍比较重要的几个模块。

**BPE Encoding**

部分分词法，能够得到英语中前后缀和词根，学习更多的数据。

算法如下：

1. 将句子拆分成字母，字母变为“子词”
2. 合并其中两个相邻的子词成为一个新的子词，新子词的得分必须是最高的
3. 不断迭代第二步，直到没有新的子词生成，即两个相邻子词生成的子词无法在词汇表中找到

**Prompt**

prompt 可以理解为预先输入的一些单词，它们先走了一遍网络，初始化了权重，因此后面的输出才会根据 prompt 的提示输出。

**RMSNorm**

公式如下：

$$
X^\prime = W \cdot \frac{X}{(\sum_{i=1}^{n} X_i^2) / n}
$$

**FFN**

公式如下：

$$
X^\prime = W_2 \left ( (W_3 X) \cdot \text{SiLU} (W_1 X) \right )
$$

其中 $\text{SiLU}$ 函数如下：

$$
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + \exp(-x)}
$$

**KV Cache**

由于 Decoder 每次推理生成一个 token，直到 token 为 EOS。每次推理得到的一个 token 会被视为新的输入再次执行推理，得到下一个 token。因此，之前生成的 Key 和 Value 矩阵可以保留下来，不需要再一次生成所有 token。

考虑到自注意力的公式为：

$$
\begin{align}
Q &= W_q X \\
K &= W_k X \\
V &= W_v X \\
\text{Attn}(Q, K, V) &= Softmax \left ( \frac{QK^T}{\sqrt{n_{dim}}} \right )V
\end{align}
$$

假设有一行新的输入 $X_n$，经过投影后变为 $Q$ 的一行新的输入，经过自注意力后的输出与 $Q$ 的其它行无关，但是需要完整的 $K$ 和 $V$ 矩阵，因此我们需要 KV Cache。新的一行 KV Cache 就是新的输入 $X_n$ 经过投影之后的结果。
