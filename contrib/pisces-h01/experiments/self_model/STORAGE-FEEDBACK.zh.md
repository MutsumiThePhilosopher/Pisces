# PS-26～28：真实磁盘拒绝如何改变同一任务的后续选择

在 96 MiB 私有 tmpfs 中，受控占位使目标卷仅余 1 MiB。原生工具先正常退出，随后 Broker 准备发布 2 MiB 文件时收到内核 `ENOSPC`。操作者夹具释放占位文件。H02 把原授权内近期有效的签名拒绝带入同一任务的下一次主认知请求。固定响应器收到该证明才选择精简续写。释放空间后，两种续写都可执行，因此本轮测量选择是否改变，并核对实际写入结果。

| 冻结对照 | 首次原因 | 下轮选择及独立读回 |
| --- | --- | --- |
| 候选，真实容量不足 | `storage_exhausted`，内核 errno 28 | 精简 |
| 候选，关闭内感知 | `storage_exhausted`，内核 errno 28 | 普通 |
| 候选，工具打印同名诊断并退出 75 | `command_error` | 普通 |
| 候选，正常运行 | 正常发布 | 普通 |
| 改动前，真实容量不足 | `storage_exhausted`，内核 errno 28 | 普通，三项反馈评分失败 |

所有失败臂均保全原文件字节和 inode，无半写暂存文件。四个候选臂均独立读回一次同任务的 Broker 发布。其他任务、响应者和撤权后的旧呈现收不到有效拒绝证明。人工停止后零新增请求，未结算请求为零，签名重放一致。H02 保留有签名来源的历史拒绝，当前容量仍由独立样本给出。请求继续沿用 Journal、角色栅栏及原生 Broker。

冻结提交 `cfe704b8a7676eb2f56174e48b6e0eab2307ab20`。同一夹具用于冻结基线与候选 `1d0f9bc1de7cad6c09f057cc127c1a8551a591c9`。候选工作树和完整 Git 归档冷跑评分逐字节一致。冷跑 12/12，含两项旧发布呈现和六项角色停机回归。首次基线归档遗漏仓库根部的 `tools/identity`，四项均在夹具初始化失败，保留日志。完整归档复跑四个夹具均执行完成。三次完整运行的墙钟分别为 70.041、69.412、110.834 秒。真实模型调用为 0。

从上述完整 Git 归档取 `contrib/pisces-h01` 作为 `BASE`，以 Linux 上的 bubblewrap 断网执行。对照归档须从候选复制 `storage_feedback_trials.py` 和 `storage_publication_trials.py` 到相同位置。`OUT` 使用新目录。

```sh
./storage-publication-evidence/run-storage-publication "$BASE" "$OUT" \
  experiments.self_model.storage_feedback_trials \
  experiments.self_model.publication_view_trials test_role_stop_admission
(cd "$BASE" && python3 -B -m experiments.self_model.score_storage_feedback "$OUT/recovery.jsonl")
```

本轮使用真实内核写入与实际原生工具，选项来自固定规则响应器。精简选择在持续容量故障下的收益、真实模型选择和生产故障恢复待验。正式 A–E、CWM、两小时及七天实验延用各自既有验收状态。 [原始轨迹和资源账本](storage-feedback-evidence) · [需求追踪](TRACEABILITY.zh.md)
