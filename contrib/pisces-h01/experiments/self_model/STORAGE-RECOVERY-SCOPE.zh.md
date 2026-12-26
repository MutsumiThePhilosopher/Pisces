# PS-27 存储不足后的实际恢复判定

原基线 `b317e8313baa8de0facb9d6ff62c5a8b46067bb1` 在签名拒绝的时效窗内保留 H02 提示，即使同一个任务已成功重试相同发布计划。冻结[三组协议](storage-recovery-scope-protocol.json)与[独立评分](score_storage_recovery_scope.py)，在同一授权和原生 Journal 上实测恢复后的认知决策。比较依据包含签名的完整发布计划摘要，摘要绑定目标以及替换前后的内容。

三个场景各由试验操作者临时将目标卷余量限制为 49,152 B。私有 tmpfs 的原生发布尝试写入 98,304 B 并返回 `ENOSPC`，原文件 inode 和内容保持，没有暂存文件残留。释放试验占用后，每组都成功发布一次并由 H01 独立签名读回。只有同任务完成相同完整计划才撤下原拒绝；同任务写到另一路径和其他任务完成原计划都保留原请求的失败证据。

| 冻结场景 | 候选下一次主认知实际收到拒绝 | 候选后续文件实占 |
| --- | --- | ---: |
| 同任务成功重试原完整计划 | 无 | 69,632 B |
| 同任务写入另一目标 | 有 | 4,096 B |
| 其他任务完成原计划 | 有 | 4,096 B |

候选从既有的当前 owner 最近 64 条 Journal 事件验证更晚的 Broker 成功终态。按任务和完整计划识别已恢复的拒绝。在下一次首次呈现前重新检查，不改变已经封存的失败或先前已呈现的记录。工具的实际文件效果与固定响应器的后续选择分别核对。各组保持原授权及预算，人工停止后没有新派送，原拒绝签名记录未被改写。

冻结评分候选 3/3、基线 2/3。基线在成功重试后仍送达原拒绝并写入实占 4,096 B。候选复跑墙钟 102.972 秒，基线 102.542 秒，两批原生测试命令均以 0 退出。外部模型调用及新增费用均为零。

运行改动固定为 `a1c48dc2db773104e321281909753cc302f2aef9`，最终夹具为 `a186c6780fb6bb552734bb3401951a0c4b45b909`。同夹具基线为 `f5cab402e4b7c96e06ea6c5d68343cae5ae190e1`，运行文件与原基线一致。原夹具用旧清单整体是否仍可派送来代替拒绝是否仍有时效。同任务其他新动作也可能使整份旧清单失效。修正后分别保留旧清单结果和经过当前首次呈现检查的快照，冻结评分条件不变。 [原始轨迹、评分与资源账本](storage-recovery-scope-evidence/)

## 复验

从完整检出的 `contrib/pisces-h01` 在断网、只读源码和 272 MiB 私有 tmpfs 中执行，`OUT` 指向隔离环境的独立可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/storage-recovery-scope.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.storage_recovery_scope_trials.StorageRecoveryScope
python3 -B -m experiments.self_model.score_storage_recovery_scope "$PISCES_SELF_TRACE"
```
