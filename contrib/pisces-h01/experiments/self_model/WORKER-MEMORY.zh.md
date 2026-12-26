# PS-27 原生工具内存失败与继续运行

三个一次性合成身份使用已有原生 Broker 和 512 MiB 工具虚拟地址空间上限。每个试验先暂存同一文件改写，再由工具进程读取自己的实际软上限。一组请求 528 MiB 的虚拟映射并得到内核 `ENOMEM`，一组不发起映射但使用相同退出码，另一组完成并解除 8 MiB 的虚拟映射。夹具不接触映射页。

| 首次动作条件 | 内核观测 | 签名动作终态 | 独立文件读回 | 随后独立任务 |
| --- | --- | --- | --- | --- |
| 超限映射 | `errno=12` | `failed`，退出 75 | 原内容及 inode 保留 | 发布一次，签名读回成功 |
| 同退出码对照 | 未请求映射 | `failed`，退出 75 | 原内容及 inode 保留 | 发布一次，签名读回成功 |
| 受限成功 | 8 MiB 映射及解除成功 | `finished`，退出 0 | 发布一次，签名读回成功 | 发布一次，签名读回成功 |

两种失败在 Broker 层均记录为 `command_error`。独立实验用探针输出的实际软上限及内核错误号区别两组。每个首个动作只尝试一次。失败后固定替身用一步收尾，无文件效果。后续独立任务在相同 Host、Journal、所有者代次及授权下成功，所有请求结算且重放一致。共 8 次固定替身调用，零外部模型调用。

冻结判据为 `dc96a95bade69208570ec6bf87150d1f9aa291a3`，试验和独立评分为 `a92a3dd2e7dc19769fb49570323e04b52a21bae3`，运行基线为 `0c95d3df8d4b12956363c7a85209eb006f92dd5a`。预跑因原生输出前面带有命令预览，整段 JSON 读取失败。正式夹具从同一动作的输出定位探针标记，再核对签名终态和文件读回。

工作区和冷归档评分逐字相同，分别通过 3/3 和 6/6。额外三项覆盖文件发布、失败写入回滚和并发工作者旧提交拦截。两版墙钟分别为 51.260 和 87.803 秒。改动记录中 `ENOMEM` 或错误地声称失败后写入发布，两个负对照的评分均拒绝。本轮实测局部工具额度拒绝及其后的继续运行。整机物理内存压力、三个并发工作者竞争和真实模型自行诊断待验。[原始轨迹、负结果与资源账本](worker-memory-evidence)

## 复建

令 `BASE` 指向固定试验提交的 `contrib/pisces-h01`，并使用新的 `OUT` 目录。复验包的 `run-workers` 使用 Linux 和 bubblewrap 建立无网络夹具。

```sh
./run-workers "$BASE" "$OUT" experiments.self_model.worker_memory_trials experiments.self_model.file_publication_trials.FilePublicationTrials test_managed_native.NativeRelay.test_M02_M05_C02_C05_C06_worker_overlap_and_stale_commit
(cd "$BASE" && python3 -B -m experiments.self_model.score_worker_memory "$OUT/recovery.jsonl")
```
