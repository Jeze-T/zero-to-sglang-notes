# Task 1 · 在 AutoDL 上部署第一个 SGLang 服务

我在 AutoDL 租到一张 RTX 3090（24 GB）。实例的 NVIDIA 驱动是 `580.76.05`，驱动报告支持 CUDA 13.0。Python 是 `3.12.3`，SGLang 是 `1.0.0`。这次部署的模型是 `Qwen/Qwen3-0.6B`。[课程 Part 0.2](https://zero-to-sglang.datawhale.cc/ch/part0/Part0-%E9%83%A8%E7%BD%B2%E4%BD%A0%E7%9A%84%E7%AC%AC%E4%B8%80%E4%B8%AASGLang%E6%9C%8D%E5%8A%A1.html)

## 我遇到的三个问题

1. **安装时找不到虚拟环境。** `pip` 和 `uv` 安装成功后，`uv pip install` 报 `No virtual environment found`。我用 `uv venv` 创建 `~/sglang-env`，激活后重新安装。依赖解析花了 6 分 57 秒，下载也很慢。排查下载时学到，`pip` 已经配置了国内镜像，给 `uv` 换源还需要显式指定 `--default-index`。[uv 的软件包索引文档](https://docs.astral.sh/uv/concepts/indexes/)
2. **FlashInfer 编译失败。** 第一次启动时，CUDA 编译器与头文件不兼容。我将注意力后端设为 `triton`，采样后端设为 `pytorch`，启动继续走到了 SGLang 的 fused RoPE 内核编译阶段。[SGLang 服务参数](https://docs.sglang.ai/advanced_features/server_arguments.html)
3. **链接器找不到 CUDA 运行库。** fused RoPE 已经编译出对象文件，随后 `/usr/bin/ld` 报 `cannot find -lcudart`。我在虚拟环境的 `site-packages/nvidia/cu13/lib/` 找到 `libcudart.so.13`，在链接命令搜索的 `~/sglang-env/lib64/` 下建立 `libcudart.so` 符号链接，并将库目录加入 `LD_LIBRARY_PATH`。重启后服务就绪。[SGLang 安装文档](https://docs.sglang.ai/get_started/install.html)

## 启动和验证

配置好上述运行库路径后，我用这条命令启动服务：

```bash
source ~/sglang-env/bin/activate
export HF_HOME=/root/autodl-tmp/hf-cache
export HF_ENDPOINT=https://hf-mirror.com

python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --attention-backend triton \
  --sampling-backend pytorch \
  --host 127.0.0.1 \
  --port 30000
```

- `/health` 返回 HTTP 200，服务通过健康检查。
- `/v1/chat/completions` 返回了 `Qwen/Qwen3-0.6B` 生成的内容，`finish_reason` 为 `stop`，输出 32 个 token。我问的是「用一句话解释什么是 KV Cache」。模型的回答比较宽泛。

## 这次的体会

原先我以为选到支持 CUDA 13 的镜像就能直接跑。实际排错时，我得分别看驱动、编译器、头文件和运行库。两次启动失败的最后一行都提到 `ninja`，但第一处错误分别指向头文件和链接器。下次碰到类似问题，我会先找第一处编译或链接报错，再检查它用的路径。
