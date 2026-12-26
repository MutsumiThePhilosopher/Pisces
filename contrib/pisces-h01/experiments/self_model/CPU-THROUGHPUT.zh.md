# PS-26 与 EX-14：可见 CPU 容量的耗时外推

以当前隔离宿主的两个获准物理核做四个交替顺序的配对。每个场景都运行两个独立子进程，各做 220 万次同一固定整数运算。先用单核相同工作做一次标定，再在每对任务开始前锁定耗时预测。预测把实测标定的累计 CPU 时间除以 H02 已签名的可见容量。独立固定对照一直用一核。关闭内感知组仍采样并执行相同实际工作，H02 视图没有容量字段。 [冻结协议](cpu-throughput-protocol.json) · [独立评分](score_cpu_throughput.py)

| 完整组实测 | 首检出 | 独立冷检出 |
| --- | ---: | ---: |
| H02 可见容量 | 1 → 2 CPU | 1 → 2 CPU |
| 两核较单核的配对中位加速 | 1.058 倍 | 1.078 倍 |
| 一核固定耗时预测的平均绝对误差 | 13.39 ms | 20.66 ms |
| 按 H02 容量线性外推的平均绝对误差 | 90.45 ms | 87.71 ms |
| 单核／两核时，两进程累计 CPU 时间的中位数 | 346.33／629.35 ms | 355.48／638.83 ms |
| 单核／两核时，累计 CPU 时间与墙钟之比的中位数 | 0.979／1.899 | 0.976／1.904 |

两个子进程的运算结果一致，两核场景确实出现重叠执行，但同量工作的累计 CPU 时间也提高。预先冻结的速度门和误差门两次均未过，保留 `FAIL`。可见 CPU 字段仍表示本环境中已有亲和度与可见配额下的估计上限。完成时间还需要同负载的实际工作计量，CPU 成本升高的根因和跨宿主泛化尚未测定。 [原始计量、两次评分和诊断比值](cpu-throughput-evidence/)

冻结方案 `b71a0c962b08e6e836ad0fe4b5d8802fee2c35dd`，两次冷跑代码 `ccbb9245187b314e7c0e90ac0c58d3ed1e5bf4c5`。试验只从原先可用的五核中取两个，没有改动 cgroup 配额，结束后恢复原亲和度。已有 Journal 与额度不变，模型派送和工具动作均为零。独立评分拒绝替换签名采样来源、修改工作结果、把预测移到工作完成后及账本差异四个反例。生产调度采用原有规则。真实模型能否提高决策质量仍按正式验收记录。 [反例原始评分](cpu-throughput-evidence/negative-controls.json)

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.cpu_throughput_trials
python3 -B -m experiments.self_model.score_cpu_throughput "$PISCES_SELF_TRACE"
```
