# PS-26 与 EX-14：同权限范围的耗时经验校准

前次试验确认，在同一现有宿主，H02 的两核可见上限并未令固定工作量接近两倍加速。本轮在两份冷检出中提前分别采集三次一核、三次两核的两进程任务。每个进程做 220 万次固定运算。冻结两种宽度的耗时中位数，然后预测未用于校准的 110 万和 330 万次工作。预测只读取当前已签名的 H02 宽度及此前校准，用新的实际完成时间评分。对照包括始终用一核标定、按可见核数线性外推、交换两种宽度的历史。 [冻结顺序、权限及评分阈值](cpu-latency-calibration-protocol.json)

| 预测方式 | 首检出平均绝对误差 | 独立冷检出平均绝对误差 |
| --- | ---: | ---: |
| 按相同宽度历史校准 | 18.42 ms | 41.10 ms |
| 固定一核标定 | 18.29 ms | 40.81 ms |
| 可见容量线性外推 | 84.78 ms | 114.10 ms |
| 交换宽度历史 | 18.23 ms | 44.89 ms |

按宽度校准在两次均减少线性外推误差，但相对固定一核的误差分别增加 0.69% 和 0.72%，也未在两种任务大小上同时达到非劣。冻结联合门两次均为 `FAIL`。现有 H02 容量继续表示可见上限，现有调度保持原规则。 [首跑、冷跑、逐工作量评分](cpu-latency-calibration-evidence/)

固定代码和协议 `a170c36074f52c280e2fb4419062888afe1360db`。独立评分拒绝五种改写，涵盖替换已冻结的校准、把预测移到完成之后、换成无关采样来源、完成量改变、额度改变。两次测试分别耗时 9.130 和 9.568 秒。每次只取原获准集合内的两物理核，测试后亲和度恢复、Journal 可重放、原许可不变，零模型派送及正式工具动作。结果覆盖本宿主的固定运算，两台物理宿主的差异及真实调度收益仍待验。 [负对照及资源账](cpu-latency-calibration-evidence/negative-controls.json)

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.cpu_latency_calibration_trials
python3 -B -m experiments.self_model.score_cpu_latency_calibration "$PISCES_SELF_TRACE"
```
