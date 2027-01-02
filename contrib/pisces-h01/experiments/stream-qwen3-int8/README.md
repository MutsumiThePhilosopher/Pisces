# Stream-Qwen3-8B INT8

从 Hugging Face 的 `JonasGeiping/stream-qwen3-8b` 固定版本
`54c7451bfcccecc233fad91affa68563d1de9d66` 生成 CPU 推理包。

线性层和词嵌入按输出行对称量化为 INT8，每行附一个 FP32 缩放值。线性层优先使用 PyTorch FBGEMM 动态 INT8 内核，也支持只提供 oneDNN 的 PyTorch CPU 构建。归一化、激活和注意力以 FP32 计算。运行器引用该版本的模型类和词表，保留十个通道、通道嵌入、行内隔离的注意力掩码和预热提示。

## 在 Linux x86-64 上运行

服务器需要 4 vCPU、16 GB 内存、支持 AVX2 的 CPU 和 Python 3.11 或 3.12。将整个 `int8` 目录复制到服务器，例如 `/opt/stream-qwen3-int8`。在该目录中执行以下命令。

```sh
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
.venv/bin/pip install -r requirements.txt
.venv/bin/python runtime.py run --rows 20 --text 'What is 7 times 8?'
```

`runtime.py run --rows 0 --tick 1` 会连续生成，每行输出十个 token ID。可直接运行 `runtime.py serve`，或使用包内的 systemd 单元常驻。安装单元前，创建 `stream-qwen3` 服务账号并确保它能读取推理包。服务默认监听本机回环地址。

```sh
sudo install -m 0644 stream-qwen3-int8.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now stream-qwen3-int8.service
curl -fsS http://127.0.0.1:8768/health
curl -fsS http://127.0.0.1:8768/step \
  -H 'Content-Type: application/json' \
  -d '{"text":"What is 7 times 8?","rows":20}'
```

`/step` 将用户文本放入第一个通道，每步处理一个用户 token，并推进当前会话。每次可请求 1–32 行，响应附带十列 token ID 和本批次的可见输出。单个工作进程串行推进行。重启时重新预热，会话从头开始。

默认上下文保留最近 256 行，即 2,560 个通道 token，FP32 KV 缓存数据约 720 MiB。缓存满后按整行覆盖最早的行，仍保留绝对行位置，适用于单个长时间运行的会话。可通过 `--window-rows` 在 16–512 行间调整。systemd 单元限制为 4 核 CPU 配额、14 GiB 内存和 0 swap，故障后会重启服务。

## 复现量化

使用同一套 CPU Python 依赖执行下列命令。下载目录中包含原始 BF16 权重和上游推理代码。量化器校验原始权重和词表的 SHA-256，并将输出分片哈希写入 `manifest.json`。

```sh
hf download JonasGeiping/stream-qwen3-8b \
  --revision 54c7451bfcccecc233fad91affa68563d1de9d66 --local-dir source
python quantize.py source int8
```

上游以 Apache-2.0 发布。 [模型卡](https://huggingface.co/JonasGeiping/stream-qwen3-8b)

## 本机观测与基准

在本目录使用已量化的模型启动三路观测页。

```sh
python local_observatory.py --model int8
```

浏览器打开 [本机观测页](http://127.0.0.1:8770/)，可观察训练编号为 0、1、2 的 User、Output、Analytical。十流推理仍可通过 `runtime.py` 使用。

四核 Linux x86-64 实测连续推理 270 行，窗口 256 行。cgroup 内存峰值约 11.36 GiB，预热后约 2.09 行/秒，内存上限 14 GiB，swap 上限为零。这个数据来自一次限定长度的真实权重运行。[基准指标](benchmark-linux-four-core.json) · [量化分片参考摘要](reference-manifest.json)
