---
title: Kokoro 模型结构分析&部署
date: 2025-02-27 22:36:02
tags:
published: false
hide: true
---

## 出发点

[kokoro](https://github.com/hexgrad/kokoro) 是一个 82M 的 TTS 模型，在 [TTSArena](https://huggingface.co/spaces/TTS-AGI/TTS-Arena) 上排名第二。基于之前在 {% post_link minicpm-o-2-6 MiniCPM-O-2_6 模型结构介绍 %} 上的基础，我们分析一下 kokoro 模型结构，尝试完成 [Feature Request: Add support for Kokoro TTS | llama.cpp](https://github.com/ggml-org/llama.cpp/issues/11050) 这个 issue。

注意到，[sherpa-onnx for Kokoro](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html) 已经提供了 ONNX 实现，我们可以基于这个模型文件对模型结构进行观察。

