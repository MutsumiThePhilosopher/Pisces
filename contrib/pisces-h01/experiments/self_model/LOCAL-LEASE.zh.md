# PS-26～28 仅本地授权的能力投影

签名租约限定仅本地运行时，Gateway 和账本都拒绝对现有两个外部后端的请求，旧 H02 仍把两者标为可用，预测下一次调用后的许可余量，还给 H03 提名一张远程许可告警。候选用同一签名配置判断当前能否调用模型。标称许可余量继续作为实际账本观测，两个外部后端的当前可用性为否，下一次模型调用的输出和许可余量保持未知。 [冻结协议](local-lease-protocol.json) · [评分器](score_local_lease.py)

| 对照 | 候选实际结果 |
| --- | --- |
| 仅本地，标称剩一份 | 两个后端的 Gateway 请求与账本预检均拒绝，零派送、零工具效果，H03 没有远程许可告警 |
| 仅本地，真实磁盘压力 | 私有 tmpfs 的传感器读数与独立宿主读取一致，空闲空间 284,508,160 → 250,937,344 → 284,467,200 B。存储建议进入同一 H03，释放后退出，H02 三次持续更新 |
| 普通已授权对照 | H02 与实际原生请求均显示两后端可用。预算按一份结算，文件效果发布一次，由独立签名观察器读回 |
| 显式签发新租约 | 同一身份由仅本地切换为普通授权，使用新代次和不同签名授权。旧租约零派送，新的普通请求实际发布一次并读回 |

冻结基线 `c11e65d8ba0a119f4556058faeb22f558031c60a` 为 1/4，运行候选 `73a63691e4c53ee9d76be203856b5d02d78774ce` 为 4/4。基线前三组失败来自投影和建议，授权门本身均复验一致。初次夹具的后端份额超过总许可，原生授权拒绝，保留日志。调整备用后端份额后继续使用冻结的一份标称许可和原验收门。既有本地 owner、重启与对账 22/22，既有后端支持和限频 8/8。五种改写轨迹的反例均被评分器拒绝。 [原始读回、授权轨迹、反例与资源](local-lease-evidence/)

实验使用断网 Linux、原生签名 Journal、272 MiB 私有 tmpfs、实际本机文件效果及离线提供方替身。外部模型调用、新增费用和部署均为零。正式 A–E／CWM、真实模型决策效果、四号真实私有恢复、跨机和七天依各自台账。

在候选的完整检出进入 `contrib/pisces-h01`，使用锁定 Python 3.12.14、SQLite 3.53.1，并将 `OUT` 指向隔离证据目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.local_lease_trials
python3 -B -m experiments.self_model.score_local_lease "$PISCES_SELF_TRACE"
```
