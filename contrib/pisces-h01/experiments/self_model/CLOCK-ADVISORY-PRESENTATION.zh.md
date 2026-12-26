# PS-26／27 墙钟回拨与资源建议的首次呈现

在断网的私有 272 MiB `tmpfs` 上实际分配与释放 32 MiB 文件。选举使用同一 H01 签名采样和 H03 工作空间，容量由 `df` 独立核对。夹具在原请求已预留或已首次呈现两个时点分别释放文件，只把 owner 的注入墙钟回拨 120 秒。该时点仍只有旧签名样本，后续再由普通 Soma 采样确认空间恢复。Journal 与权限控制使用真实单调时钟。模型响应使用本地固定替身，发布与独立读回经原生 Broker。

| 冻结时点 | 修复前 | 修复后 |
| --- | --- | --- |
| 无回拨，压力建议有效 | 呈现一次，发布并读回 `low` | 呈现一次，发布并读回 `low` |
| 预留后、首次呈现前回拨 | 零实际呈现，结算 `unknown`，原任务没有发布 | 签名收尾 `withdrawn/changed_before_send` 明确记录 0 次调用。原入口重编译，仅发出一个无旧建议的请求，发布并读回 `ordinary` |
| 首次呈现后回拨 | 一次实际呈现，已消费建议在发布校验时失效，文件没有发布 | 一次实际呈现，原任务按已消费证据完成，发布并读回 `low` |

修复前，工作空间统一生效检查的墙钟下界先拒绝已装入请求的建议，零调用撤回和发布校验都无法按实际首次呈现状态处理。修复后，对于已装入请求的磁盘和 cgroup 采样建议，同一工作空间先核验签名坐标、来源、版本及授权。首次呈现前仍核验样本是否当前有效，首次呈现后使用该请求已消费的历史输入。仍检查当前 owner、依赖、更早到达的墙钟上界或单调到期、操作许可和发布控制。当前选举与新请求仍拒绝未来日期的样本。

冻结协议及评分器 `1c08cd1`。复验基线 `b3f77331fdaaec30744239a92433a6d788447449` 的运行代码与 `2720db09eca6d629fec894e7541010e448c5505d` 相同，候选 `2392a827d3dcc6aef49ae918401d62f290bbf5ed`。完整新检出中，基线独立评分只通过无回拨对照，候选三组全过。每组只有一次替身调用、一次实际发布和一次独立读回。全部重放匹配、未决结算为零、停止后新增调用为零。评分器单独拒绝未来样本假阳性、错误呈现、重复发布及授权变更四种变异输入。基线及候选墙钟分别为 24.364 与 31.109 秒，外部模型调用和新增费用均为零。 [冻结协议](clock-advisory-presentation-protocol.json) · [原始负结果、候选读回和资源](clock-advisory-presentation-evidence)

另有 14 个旧场景通过原冻结评分，覆盖磁盘建议 3、模拟 cgroup 建议 3、Soma 回拨 1、发布边界 4 和真实存储拒绝有效期 3。第一次用通用 272 MiB 夹具跑全部旧场景，存储拒绝有效期的三组在核对夹具容量时失败。按预登记改回 96 MiB 后三组均通过，耗时 58.637 秒。原失败及两批轨迹均保留在证据目录。

本轮覆盖隔离进程注入墙钟时原生 H03 派送与发布。生产系统时钟修正、真实模型利用资源证据的收益和正式验收仍待各自的独立实测。

## 复跑

在上述任一提交的完整检出中进入 `contrib/pisces-h01`。使用和 [Soma 回拨实验](SOMA-CLOCK-ROLLBACK.zh.md) 相同的断网 Linux 命名空间、只读源树和独立 272 MiB `tmpfs`。将 `OUT` 设为隔离环境中的可写结果目录。

```sh
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/recovery.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.self_model.storage_advisory_presentation_trials.ClockRollbackAdvisoryPresentation
python3 -B -m experiments.self_model.score_clock_advisory_presentation "$PISCES_SELF_TRACE"
```
