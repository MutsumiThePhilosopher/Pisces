# PS-26/27 磁盘建议的首次呈现时效

在私有 272 MiB tmpfs 内，用 32 MiB 临时文件改变工作区余量。真实 `statvfs` 样本由 H01 签名，独立 GNU `df` 读回核对。低余量时，H02 用原生样本推导建议，H03 唯一工作空间选中它。三个冻结对照使用同一个权限形状、既有 Broker 和固定本地模型替身。

| 磁盘样本与首次呈现的顺序 | 原请求 | 实际文件独立读回 |
| --- | --- | --- |
| 当前仍低余量 | 呈现原建议，1 次替身调用 | `low`，一次发布 |
| 预留后、首次呈现前释放并签入新样本 | 原请求零调用撤回，按已授权入口重新编译。新请求没有旧建议 | `ordinary`，一次发布 |
| 首次呈现后释放并签入新样本 | 原请求按已消费的历史输入正常结算，1 次替身调用 | `low`，一次发布 |

原版在第二组把已被更新样本取代的建议呈现给替身，并写出 `low`。候选编译时滤去已过期或被替代的磁盘建议，并在首次派送时复核实际携带的建议源。若预留完成才失效，按既有 `changed_before_send` 路径证明零发送，权限、预算和后续合法准入继续由原控制器裁定。历史 H02 快照保留原 `observed_at` 和原签名出处。三个对照在人工停机后均无新增派送，授权指纹一致、未结算为零，Journal 重放一致。

冻结方案和原生产基线对照见 `2053bf0a0b7972c811653d51a7da1ba0d8b9965de7` 的试验，候选 `4e22d3b45bdfb91bc867eaa7b1cd87a5b9f20b0e`。验分按实际替身呈现计数，撤回臂另须签名调用数为零。最终基线只有预留后、首次呈现前一组评分失败。完整冷检出上的两次执行均通过，三臂独立评分 `PASS`。定向运行耗时 30.544 秒。含 CWM 共用输入和提供方旧建议的兼容批次 8/8，耗时 46.097 秒，外部模型调用 0。给已撤回的原请求填入一次调用或标为已呈现的两个评分负对照均被拒绝。

该证据覆盖合成任务中实际宿主磁盘恢复与预留后的首次呈现闸门。生产适配器在途取消、真实模型对建议的使用及持续磁盘耗尽仍待验。 [冻结判据](storage-advisory-presentation-protocol.json) · [基线、冷跑、独立评分及 CPU 记录](storage-advisory-presentation-evidence)

```sh
# 从完整候选检出的 contrib/pisces-h01 运行，使用 272 MiB tmpfs 和无网络命名空间。
export SHELLM_ENV=local PYTHONPATH=.:tests PISCES_SELF_TRACE=/absolute/new-output/recovery.jsonl
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.storage_advisory_presentation_trials
python3 -B -m experiments.self_model.score_storage_advisory_presentation "$PISCES_SELF_TRACE"
```
