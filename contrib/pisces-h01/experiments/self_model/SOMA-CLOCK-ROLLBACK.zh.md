# PS-26／27 墙钟回拨后的 Soma 恢复

在断网的私有 272 MiB `tmpfs` 里分配与释放 32 MiB 文件。夹具只改动隔离 owner 的墙钟，控制器及 Journal 的单调时钟继续向前。磁盘容量来自实际 `statvfs`，另用 `df` 独立核对。五步按固定顺序记录 H01 签名样本、H02 来源和 H03 当前建议。

| 冻结时点 | 基线 | 候选 |
| --- | --- | --- |
| 分配前 | 记录实际宽裕余量 | 同基线 |
| 分配后，在正常冷却期内 | 复用上个有效样本 | 同基线 |
| 墙钟回拨两个采样间隔，实际余量仍低 | 继续返回旧样本，时间戳位于未来，H02 拒绝使用 | 当次重采并签名，H02 引用新源，H03 选中 `storage_margin` |
| 释放文件，在新采样冷却期内 | 继续返回未来时间戳的旧样本 | 复用新时钟下的有效压力样本 |
| 新采样满一个间隔 | 旧时间戳仍领先 30 秒，容量未知 | 实测确认恢复，H03 退出旧建议 |

Soma 缓存现在只复用年龄介于零和采样间隔之间的读数。新样本按原 H01 签名、H02 校验和 H03 选举流程进入单一 Journal。实验中同一授权指纹保持，显式停止后原派送入口拒绝任务，Journal 冷重放一致，模型调用及工具动作均为零。独立评分还拒绝将回拨后的可用读数指回旧样本或记录额外模型调用的两个对照。

预登记 `34fa4d1`，原生产基线 `eec7dc477eb83c7b88206193faa635b1fb42fa66`，候选 `8a364cd`。基线在 H02 观测和 H03 建议两项失分。候选全部冻结判据通过，连同原 Soma 与 H02 采样回归共 4/4，耗时 10.243 秒。真实存储压力的三组既有对照也通过原评分，耗时 54.039 秒，明确任务均完成一次 Broker 发布和独立读回。 [冻结协议](soma-clock-rollback-protocol.json) · [独立评分及原始证据](soma-clock-rollback-evidence)

本次覆盖墙钟回到上次采样之前的路径。宿主系统时间未被修改。真实模型、生产连续运行和正式验收仍按原台账。

在完整检出的 `contrib/pisces-h01` 中，用网络隔离的 Linux 命名空间和独占 272 MiB tmpfs 作为 `/tmp`。`OUT` 设为可写的新结果目录。测试前校验容量和原磁盘底线。

```sh
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/recovery.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.soma_clock_rollback_trials
python3 -B -m experiments.self_model.score_soma_clock_rollback "$PISCES_SELF_TRACE"
```
