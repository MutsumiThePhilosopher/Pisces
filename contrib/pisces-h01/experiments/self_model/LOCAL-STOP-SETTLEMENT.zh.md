# PS-27 本地镜像预留后的停止结算

冻结对照在真实本地镜像预留已确认、尚未创建模型适配器任务时分别停止角色或暂停 owner。复用原 H01/H02/H03 的磁盘恢复条件与注入墙钟，按原生控制先停止，再释放预留后的测试屏障。两组都没有首次呈现、模型调用或文件动作。

| 操作者控制 | 基线结算及冷读回 | 候选结算及冷读回 |
| --- | --- | --- |
| 停止 monolith | `before_dispatch`，未知调用，须对账 | `stopped_before_send`，0 次，已撤回，无需对账 |
| 全局暂停 | `before_dispatch`，未知调用，须对账 | `stopped_before_send`，0 次，已撤回，无需对账 |

候选只在模型任务尚未创建、无呈现、已收到原生本地镜像确认、请求与载荷摘要匹配且明确收到停止或暂停时确认零调用。Gateway 以内部证据标志交给既有 Ledger，适配器返回相同原因文本不会单独取得该结算资格。仍占用原始许可，保留停止状态、撤权控制及同一 Journal。外层镜像的回执继续走已有证明路径。

角色停止与全局暂停均先于签名终态，冷读回保留原控制与计算账。候选独立评分 2/2，基线 0/2。没有重启、续权、派送或文件效果。首次呈现前后重选、预约间隙、未知账目及原生续接等 23 项旧回归通过。基线耗时 13.151 秒，候选 13.382 秒，兼容批次 105.997 秒。外部模型请求与新增费用均为零。 [冻结协议](local-stop-settlement-protocol.json) · [原始控制、冷读回与评分](local-stop-settlement-evidence)

基线 `8dc6162cb4e41271b23c884a9ab8dae611811ee2` 的运行代码与 `571f8b4` 相同，冻结协议与评分器 `33ba5f2`，候选 `12c71b042c788320028fa5aa77782731d90fdeb7`。从完整检出的 `contrib/pisces-h01` 在独占 272 MiB tmpfs 及断网 Linux 命名空间中复跑。将 `OUT` 设为可写证据目录。

```sh
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/recovery.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.self_model.storage_advisory_presentation_trials.LocalStopSettlement
python3 -B -m experiments.self_model.score_local_stop_settlement "$PISCES_SELF_TRACE"
```
