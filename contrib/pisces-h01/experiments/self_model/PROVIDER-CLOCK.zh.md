# PS-26／27 后端健康证据在时钟修正后的有效性

固定基线 `82d3e9ba82f2e949136fcbf0155a8a2bd93bec5e`。协议、实验程序和评分器先落在 `e37dc85d192bc82f8e15c4205a88a0af8948358a`，随后才运行基线。候选为 `f2f940457c5cf2f34973b94e21bb373800aedb35`。四组都有同一原生 DeepSeek 适配器提交的计量容量拒绝，H02 引用签名终态，H03 在广播开启时选中建议。用两个独立夹具时钟改变时间关系，保持现有授权和调度入口。检查旧选举期间没有补跑 H02 或 H03。 [冻结协议](provider-clock-protocol.json) · [独立评分](score_provider_clock.py)

| 冻结条件 | 基线 | 候选 |
| --- | --- | --- |
| 拒绝在两个时钟下均仅经过 200 ms | 旧建议有效，新任务走 Codex | 同样生效，切换事件引用选举及拒绝 |
| 墙钟仅经过 300 ms，单调时间已过 2,050 ms，工作空间自身尚未到期 | 旧建议有效，新任务误走 Codex | 健康证据为未知，旧建议退出，新任务走 DeepSeek |
| 签名成功终态已结算，墙钟回拨后该终态暂时落在未来 | 旧拒绝在工作空间重新有效，后续任务仍走 DeepSeek | 健康证据为未知，旧建议退出，后续任务走 DeepSeek |
| 关闭自我调节广播 | 无选举，新任务走 DeepSeek | 同样无选举，新任务走 DeepSeek |

候选先按同一 owner、授权、后端、模型和围栏下的 Journal 序号确定最新闭合回执，再分别核对墙钟及当前启动内的单调时长。若最新回执超龄或时间不一致，读数为未知。H02、H03 提名和新任务派送共用这一判断。原计量拒绝仍可从历史审计读取。真正在有效期内的建议仍能让一个独立新任务选择授权内的备用后端。

基线 2/4，候选和独立完整新检出均为 4/4，候选的归一化评分逐字节一致。四组各有一次可用的新任务和一次额度结算，随后暂停均拒绝新派送，原授权、签名重放和作用域检查均通过。改写单调时间、后端、替代回执序号或暂停后额度的四个评分反例均被拒绝。原后端建议、协议终态分别复跑 4/4、7/7。 [原始观测、保留的负结果及资源记录](provider-clock-evidence/)

两个时钟和提供方帧均使用本地夹具。实际经过的是原生 Gateway 派送、计量终态、Journal 和 H03 选举。外部模型、工具动作、会话迁移和新增费用为零。真实服务故障、生产机器改时和正式 A–E／CWM 本轮为 `NOT_RUN`。

同一完整检出中的自我模型面板 16/16，评分摘要与上一候选逐字节一致。三线联合 3/3，四次呈现的固定 NI-5 影子均无行动权限，CWM 修订使独立文件读回从 `east` 变为 `west`。持续原生 7/7，独立读回确认正常组收到一次桌面输入，撤权组为零，两组均重启成功。首次持续回归使用模块入口，额外枚举了桌面派生用例。我停止该批并用冻结的测试类重新运行，原日志随证据保留。30 项固定公开输入和九个锁定依赖已核对。 [联合与持续原生记录](provider-clock-evidence/)

## 复建

在完整 Git 检出的 `contrib/pisces-h01` 执行，使用 Python 3.12.14、断网 Linux 命名空间和私有 tmpfs。 `OUT` 指一个新建的可写证据目录。原生回归使用原协议、固定公开输入与锁定依赖。 [统一候选复建说明](CURRENT-JOINT-RECHECK.zh.md)

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_PROVIDER_RESOURCE_TRACE="$OUT/clock.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.provider_clock_trials
python3 -B -m experiments.self_model.score_provider_clock "$PISCES_PROVIDER_RESOURCE_TRACE"
```
