# Task 2 · 推理入门

参考课程：[第 2 章 推理入门](https://zero-to-sglang.datawhale.cc/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.html)。

## 1. 训练和推理的区别与联系是什么？

训练会更新模型参数；推理不会更新模型参数。

训练的时候有 GT，通过因果掩码并行计算所有位置的 token，再做反向传播和参数更新；推理自回归时只能串行计算下一个 token。

训练阶段会进行大量的浮点运算；推理阶段要存储所有之前的 KV Cache，计算量小，GPU 利用率低。

训练期间可以定期用推理评估模型，评估结果可用于指导后续训练。

## 2. 对比 Prefill 与 Decode 两个阶段的区别与联系，并分析各自的性能瓶颈

Prefill 阶段要读取整段 prompt，并行处理所有 token，进行第一次 KV Cache 计算，并推理出第一个 token。算术强度大，内存流量主要包括模型权重读取、KV Cache 写入，激活值忽略不计，多个输入 token 能复用同一批权重，摊到每个 token 上的权重读取成本更低，内存流量小。

Decode 阶段，自回归阶段，每次只输入上一次生成的 token，要读取之前全部的 KV Cache，生成新的 token，写入新的 token 的 KV Cache，直到结束。每轮都要访问模型权重，低并发、短上下文时，权重读取就可能是主要成本。算术强度小，内存访问频繁。

## 3. Roofline Model 的意义是什么？

Roofline Model 横坐标是算术强度（FLOP/Byte），表示每搬运 1 个字节要进行多少次浮点运算，纵坐标是计算性能（FLOP/s），表示每秒完成的浮点运算次数。Roofline Model 可以用来判断当前 LLM 计算是 memory-bound 还是 compute-bound。峰值算力代表受限于硬件，每秒最多能完成的浮点运算次数，内存带宽代表每秒最多能搬运的字节数，拐点就是峰值算力 / 内存带宽，这时候计算能力和内存带宽达到平衡。

## 4. 如何使用 Roofline Model 判断推理过程的性能瓶颈？

比如研究「多轮对话历史变长后，单请求 Decode 会受到什么影响」，显卡 RTX 3090，模型是 Qwen3-0.6B。

RTX 3090 有 24 GB GDDR6X。HBM 带宽可以理解为目标 GPU 的理论显存带宽，对 3090 就用 GDDR6X 的数值。按 BF16、稠密 Tensor Core 口径估算，峰值约 142 TFLOP/s，理论显存带宽约 936 GB/s，拐点约为 152 FLOP/Byte，低于它就被显存带宽卡住。[NVIDIA GA102 白皮书](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)

Decode 每步基本是权重矩阵乘一个向量，Qwen3-0.6B 约 0.6B 参数，BF16 权重约 1.2 GB，每步浮点运算约 1.2 GFLOP，所以权重部分 AI 约 1，离 152 差两个数量级，已经是 memory-bound。

再算能跟多轮对话直接接上的数。Qwen3-0.6B 有 28 层、8 个 KV heads、head dimension 为 128。以 BF16 KV Cache 计，每个历史 token 占 2（K 和 V）× 28 × 8 × 128 × 2（字节），即 112 KiB。512 个 token 约 56 MiB，4096 个约 448 MiB。[模型配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)

Decode 每步要把历史 K、V 全读一遍，所以总读流量大约是权重 1.2 GB 加 KV。512 token 时约 1.26 GB，AI 约 0.95。4096 token 时约 1.67 GB，AI 约 0.72。两个数都远低于 152，所以历史变长不会把 Decode 变成 compute-bound，只是让本来就 memory-bound 的 Decode 更 memory-bound，预计表现为单步变慢、tok/s 下降。

这里采用简化理论估算，分子只考虑权重相关的浮点运算，分母假设每轮读取一遍权重和历史 KV Cache。实际 Attention 计算量、显存访问量与推理速度还需要进一步分析和测量。

## 5. RAG + LLM 多轮交互的主要性能瓶颈是什么？

RAG 检索片段和历史使输入变长，未命中前缀缓存的部分要做 Prefill，所以可能出现 compute 性能瓶颈。多轮对话历史累积又会导致大量 KV Cache 消耗显存，Decode 的读取量和显存占用越大，内存访问可能成为瓶颈，KV Cache 读取时间可能超过计算时间了，同时降低 GPU 利用率。
