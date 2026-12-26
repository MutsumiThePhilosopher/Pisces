# PS-26／27 用签名派送和终态估计计算槽占用

基线 `76105fd61dd659197315b2643dcf3f1bd1c2e90a` 的 H02 从提供方呈现与终态的墙钟时间相减。冻结三组对照中，占用同一计算槽的签名单调间隔都是 2 秒。第一份请求从原生 Gateway 结算，同一 H03 工作空间随后比较两个有来源支撑的待办。一次实际选举经原生 Launch 和 Broker 生成文件，由独立签名观察者读取所选待办的身份。 [冻结协议](occupation-clock-protocol.json) · [独立评分](score_occupation_clock.py)

| 夹具条件 | 墙钟差 | 基线 H02 | 候选 H02 |
| --- | ---: | ---: | ---: |
| 两钟一致 | +2 秒 | 2 秒 | 2 秒 |
| 墙钟快调 | +22 秒 | 22 秒 | 2 秒 |
| 墙钟回拨 | −1 秒 | 未知 | 2 秒 |

候选 `920c2c38bfd7abcde654efd0539b6dcbb5a09e2c` 用同一 grant、epoch、boot 和角色围栏下的签名 `input.presented` 与 `compute.terminal` 复算时长。只取同线程已交付且已结算的完整间隔，新请求仍依原有授权，历史终态仍可重放。手工对账终态、跨启动回执、当前围栏以外的回执和未计量请求缺少此项可用依据。

三个候选对照中，H02 的软调节项均为 −0.0061018，双待办竞争中有过占用证据的待办都低约 0.000488 分，原生派送和独立文件读回均确认另一个待办当选。快调基线将评分差放大为约 −0.005011，回拨基线为零差。在这次回拨基线实际抽样中，同分时派送的是原待办。墙钟回拨触发的首个本地输出拦截依既有校验执行，已发生的时间和计量仍可解释。 [原始竞争记录、派送和读回](occupation-clock-evidence/)

准备阶段直接向已绑定 Host 提交请求时触发了原生入口约束。另一次夹具还计入首个固定响应生成的无发布动作。正式冻结选用现有 Gateway 完成首个计量请求，后续用原生 Launch 产生实际文件，并固定一段合成服务负载供评分。第一次评分混淆了墙钟回拨下的输出可用性与签名计量，补正后对同一基线轨迹重算。原判据、冻结修订和日志随包保留。最终基线 1/3，完整新检出 3/3。

独立从负载和时间常数重计三个评分差值。改写预测时长、签名争用来源、调用数及读回的四个评分反例全部被拒绝。原 H02 回归 13/13，停机归档、复原及工作空间回归 11/11，其中确认新 owner 先将旧 Soma 视为未知，后续使用新采样和回执。自我模型 16/16，联合 3/3，持续原生 7/7，既有归一化结果匹配。固定 NI-5 在四次实际呈现中无行动权限。CWM 修订和桌面撤权继续由实际文件和 PTY 读回验证。30 项固定公开输入和九项锁定安装核验通过。 [独立复算与冷运行记录](occupation-clock-evidence/)

提供方输出和两个时钟的干预来自夹具。端到端验证包含真实本地工具效果，外部模型调用和新增费用为零。正式 A–E／CWM、真实模型收益和七天迁移本轮未验收。

## 复建

在完整检出的 `contrib/pisces-h01` 下，使用 Python 3.12.14、断网 Linux 命名空间和私有 272 MiB tmpfs。 `OUT` 为新的可写证据目录。 [同循环及持续原生复建](CURRENT-JOINT-RECHECK.zh.md)

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.occupation_clock_trials
python3 -B -m experiments.self_model.score_occupation_clock "$PISCES_SELF_TRACE"
```
