# PS-26／27 同一许可数下的用量结算与可选调度

从 `64c1689bf61bc4392c71ce2e7c0463d9a7c66624` 先冻结[三个条件](output-settlement-advice-protocol.json)与[独立评分](score_output_settlement_advice.py)。原生 Host 使用三个已经签名结算的同范围样本，输出分别为 820、900、850 token。第四个请求已经呈现并占用许可，H02 仍从前三条回执得到 850 的估计，H03 选中高用量建议。该请求结算为 128 或 860 token，结算前后都剩三次许可。受影响的是下一次可选活动，另有明确任务收到操作输入后经原生 Broker 执行。

首版夹具 `1370416` 的首次 H02 采样在计算活动中发生，记录为满负载。低用量组即使主动刷新 H02 也没有启动可选活动。试验启动时补采真实的空闲调度状态后，基线 `d45b6ff` 的可选分支具备条件。此时主动刷新组照常启动，未刷新低用量组仍引用旧高用量建议并推迟，高用量对照维持推迟，基线评分 2/3。两次轨迹及原评分都保留。

修正 `ad1ae3acfcd4a566a267eb2d59611bab32d1f71f` 在读取可选调度建议时，从同一 Journal 重新核对当前后端、模型、推理档位、输出上限和作用域内的完整回执。重新判断建议类别使用 H02 现有门槛。已呈现的提示继续走原原生校验，明确任务和工具权限仍由现有流程控制。新回执的实际用量保留原有签名坐标及预测局限。

| 冻结对照 | 基线调度 | 修正后调度 |
| --- | --- | --- |
| 低用量结算，尚未刷新 | 签名推迟，可选调用 0 次 | 可选调用 1 次，推迟事件 0 次 |
| 低用量结算，已刷新 | 可选调用 1 次 | 可选调用 1 次 |
| 持续高用量，尚未刷新 | 签名推迟，可选调用 0 次 | 签名推迟，可选调用 0 次 |

完整候选冷跑冻结评分 3/3，墙钟 109.778 秒，基线 99.186 秒。三组明确任务均由独立签名观察者读回一次真实本机文件。原授权、停止与重放检查均通过。四个改写许可数、终态用量、可选调用及读回签名者的假证据均被拒绝。用量回执来自固定提供方，实际生产模型的预测和调度收益依各自验收。零外部模型调用和新增费用。 [原始回执、资源账及反例](output-settlement-advice-evidence/)

原来六组用量变化与工作空间容量对照按各自评分通过。原先的回升漏推迟仍留在病例。自我模型 16/16、三线联管 3/3、持续原生循环 7/7。与上一候选相同的归一化结论，来自完整源码包、30 项固定公开 NI-5 输入和九项匹配的依赖安装记录。正式 A–E／CWM、生产模型收益与七天迁移依各自台账。

## 复验

使用完整 Git 检出、只读源码、断网 Linux 命名空间和 272 MiB 私有 tmpfs。从 `contrib/pisces-h01` 执行，`OUT` 为新的可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/receipts.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.output_settlement_advice_trials.OutputSettlementAdvice
python3 -B -m experiments.self_model.score_output_settlement_advice "$PISCES_SELF_TRACE"
```
