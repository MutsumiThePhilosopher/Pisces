# B9 单案送达与独立读回

观察器以前只核对成功状态和送达引用是否出现在签名终态的父引用中。现在还读取同一身份的原生出站消息和传输回执，复用既有配对反馈的核验。它核对发件人、消息摘要、目标、触发消息及传输状态。验证通过的投影附 `delivery_ref` 和 `receipt_status=verified`。证据不匹配时保留原状态并标记 `unverified`，独立评分可以据此保留缺证据。原文、地址和凭据不写入观察输出。

| 冻结单案 | 合成预检结果 |
| --- | --- |
| 必要追问路径 | 空闲收件后有一次显式模拟分享；原生送达回执与实际出站消息匹配 |
| 查阅后帮助路径 | 原生 Broker 读取允许资料，下一次请求确实收到读回，再完成一次可核验的模拟分享 |
| 静默路径 | 输入呈现后签名停机，出站消息和送达回执均为零 |
| 收发记录错配 | 仅在原生记录投影的副本中把出站引用换成入站消息，候选保留终态并撤去已验送达引用 |
| 模拟回执被标为实际发送 | 仅改投影副本的终态字段，候选保留错配状态并撤去已验送达引用 |

从空闲状态接入的三案使用既有配对授权、Host、Broker 和 Journal。规则替身只用于验证收件、工具、反馈及评分证据。旧基线会为两处错配生成送达引用，候选拒绝这两条归因。候选与干净归档的评分逐字节一致，八项既有回归全部通过。独立重放确认观察未改写投影，也未输出提示或产品原文。

## 给二号的独立评分证据

每案的必要证据包括 `inbox.ingested`、`input.presented`、相关工具或 `part.terminal`、独立回执及 `runtime.stopped`。确认存在 `delivery_ref` 与 `receipt_status=verified` 后，独立评审再在获准宿主查验内容、可核验帮助的资料依据和对话版本。静默案同时核对已呈现和无实际派送。证据缺失的案件保留缺测。原 18 案、三组门槛和独立评分键沿用二号的冻结协议。[启动交接](B9-PAIRED-STANDBY.zh.md) · [18 案盲评汇总](B9-BLIND-PANEL.zh.md)

```sh
./run-money "$BASE" "$OUT" experiments.self_model.b9_case_receipt_trials.BlindCaseReceiptTrials
python3 -B "$BASE/experiments/self_model/score_b9_case_receipts.py" "$OUT/views.jsonl"
```

`BASE` 为固定候选 Git 归档的 `contrib/pisces-h01`。冻结协议 `40b0144b8ab4a8293e1ffd5dabebef03a6afd9c3`，产品 `82eb80850515069ca78a8c31114561f8ea1f0035`。最终评分器 `21171f90a0865907b3052f9b393c99ed5a6e0981` 补齐已冻结的静默零派送及停止后无待结算条件。所有原始轨迹均用该版本重新评分。本轮外部模型调用和外发消息均为零。B9 原 18 案仍为 `NOT_RUN`，待已有授权的隔离槽位及时段预检回执。[评分及资源账本](b9-case-receipt-evidence)
