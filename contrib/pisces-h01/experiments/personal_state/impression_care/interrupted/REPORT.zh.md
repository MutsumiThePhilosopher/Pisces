# 休眠关切在计算前中断后的接续

从 `06f12e8` 复用原生休眠启动。旧基线在已签名选中关切、尚未启动 Host 服务时结束租约。新租约复核同一历史证据，原恢复结果为 `discarded`，机会被永久消耗。相同反例的运行错误保存在复验包。

候选沿用原生 Journal 的启动记录。当旧启动仍对应同一工作集，且在签名窗口之后没有服务、计算或动作记录时，原生冷恢复可在同一事务内写入一次接续资格。后续计算仍需要有效新授权和 H03 再次选中同一证据。第二次中断、撤回与已开始计算的请求继续适用原安全边界。对于未决执行，仍由对账决定结果。

| 冻结场景 | 工程结果 |
| --- | --- |
| 首次中断发生在服务开始前 | 新租约接续一次。本地草稿的动作、shell step 和独立签名观察一一绑定。之后续签没有第二次启动。 |
| 接续机会再次在服务开始前中断 | 原生记录封住同一证据，下一租约零启动。 |
| 续签的资料范围遭拒绝 | 零启动、零派送。 |

三个场景在本地及总整合参照 `384baf4258d26a79fd0d2e31308abeb87aedaf4c` 冷复跑全部 **PASS**。既有回访与 Care 恢复兼容测试 17/17。总整合冷复跑还通过原休眠关切 36/36 和六个边界探针，重派、撤权、拒绝及错误读回继续按原门槛处理。

这轮验证获准的合成冷接续。主机完全断电或没有运行窗口的情形未测。真实个人资料迁移、四号真实模型和自然观察均为 **NOT_RUN**。ArcServer 原 B9 仍记 `0/18`。已经通过的 18 案、42 条开场属于本机签名预检。有效隔离时段、额度绑定、同次独立效果路径等待获准回执。 [共享状态](https://docs.google.com/document/d/1_rdZkl1tJQ4JwfPhQ4mHeN-la01J7MzF/edit)

## 复现

从 `contrib/pisces-h01` 在允许本地原生 Broker socket 的 Linux 隔离环境中执行，三个场景各指定一个新的输出文件。

```sh
export PYTHONPATH=.:tests SHELLM_ENV=local
python3 -B tests/reap.py python3 -B -m experiments.personal_state.impression_care.interrupted.run restart_once /tmp/ps04-resume.json
python3 -B tests/reap.py python3 -B -m experiments.personal_state.impression_care.interrupted.run repeat_limit /tmp/ps04-second-loss.json
python3 -B tests/reap.py python3 -B -m experiments.personal_state.impression_care.interrupted.run refused_renewal /tmp/ps04-refusal.json
```
