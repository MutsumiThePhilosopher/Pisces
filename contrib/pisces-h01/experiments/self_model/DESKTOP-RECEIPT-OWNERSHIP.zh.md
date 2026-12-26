# PS-27／28 暂停后的桌面回执与预算准入

对照 [Pisces 需求规格 v0.2](https://drive.google.com/file/d/1mAixBpPq1H89amNogTXB-Gyc1gb8K280/view) 的 PS-27、PS-28、EX-15 和 EX-20。以总整合 `e8488e9290a2820b8ead98ecfad6a418c0334ab2` 为运行基线，先在 `27b545a` 和 `4faa29d` 冻结[三组协议](desktop-receipt-ownership-protocol.json)与[独立评分器](score_desktop_receipt_ownership.py)。完整新检出的固定模型替身从原生适配器提交本地 PTY 输入。独立应用向文件追加实际收到的字节。本地夹具只延迟真实设备驱动的返回，暂停通过既有 Gateway 控制。现有桌面桥、Broker、Journal 和预算系统负责执行及收尾。

| 固定场景 | 签名终态与新授权 | 实际 PTY 输入次数 | 基线／候选墙钟秒 |
| --- | --- | ---: | ---: |
| 正常回执 | 原终态为 `action.terminal`。新授权可只读观察替换设备 | 1 | 22.159／23.019 |
| 同一所有者内迟到 | 暂停后先记 `unknown`，再用绑定的 `action.reconciled` 关账。旧设备仍故障锁定，结算没有产生新的应用作用。新授权可只读观察 | 1 | 19.506／20.405 |
| 原所有者退出后迟到 | 原动作保留为 `unknown`，拒绝启动新原生 owner。基线错误创建了有效本地预算；候选预算未创建 | 1 | 13.023／13.752 |

基线 `9fa7e33fb4ab48a55dec365160d8bdaee8072b14` 三组都遵守暂停及至多一次输入，独立评分为 2/3。候选 `9c0d2afe91e0841032293a8e2cfcf2076fcac44b` 在 `Host.__aenter__` 的原生动作恢复和对账拒绝之后才创建本地预算，保留既有 owner 检查及签名终态。冷复验 3/3、九项判据全过。三组的暂停后新增呈现均为零。退出后的真实晚回执没有被写入后续授权，候选保留未知处理与回执校验。更换设备未收到任何输入。九项旧工程回归通过，覆盖按作用域停止、原生文件作用、冷恢复及迟到回执，墙钟 50.057 秒。 [基线、候选原始轨迹和资源账本](desktop-receipt-ownership-evidence/)

驱动返回的时序由夹具控制，PTY 应用、追加字节、暂停、预算和签名重放为实际本机执行。外部模型调用和新增费用均为零。真实模型的维护选择、物理跨机迁移及正式验收依各自台账。

## 复跑

按[锁定环境](../three_line_integration/SUSTAINED-RUNTIME.json)配置 Python 3.12 和文字桌面依赖，从候选完整检出的 `contrib/pisces-h01` 执行。使用无网络 Linux 命名空间、只读源码和 272 MiB 私有临时文件系统。`OUT` 为新建的独立可写证据目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/receipt.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.desktop_receipt_ownership.DesktopReceiptOwnership
python3 -B -m experiments.self_model.score_desktop_receipt_ownership "$OUT/receipt.jsonl"
```
