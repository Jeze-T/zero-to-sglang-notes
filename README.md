# Zero-to-SGLang 学习笔记

这里记录我学习 Datawhale《Zero-to-SGLang》时做过的实验、遇到的问题和验证结果。[课程主页](https://zero-to-sglang.datawhale.cc/)

## 笔记目录

- **Task 1 · 部署第一个 SGLang 服务**。在 AutoDL 的 RTX 3090 上运行 Qwen3-0.6B，记录 CUDA 环境排查、注意力后端切换，以及健康检查和对话接口的验证过程。[阅读笔记](notes/task01.md)
- **Task 2 · 推理入门**。学习训练与推理、Prefill 和 Decode、Roofline Model，并计算长对话场景下的算术强度和 KV Cache 大小。[阅读笔记](notes/task02.md)
- **Task 3 · GPU 入门**。学习 CPU 与 GPU 架构、Warp 调度与延迟隐藏，以及 Prefill 和 Decode 的性能瓶颈与优化手段。[阅读笔记](notes/task03.md)
