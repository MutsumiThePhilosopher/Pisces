# PS-26／27 普通认知请求里的剩余许可

H02 的签名采样在 `2d45d32dc0f511fff415ecd0e5559af849227d29` 上会反映当时的总许可和后端许可状态。在随后送入普通提示时，前一个请求已结算仍可能显示后端被占用，已用许可仍可能显示可用。五组冻结对照共用实际的原生 Launch、Gateway、Journal、Broker 发布及独立签名读回，关闭 H03 调节广播以单验普通 H02。 [冻结协议](permit-view-protocol.json) · [逐项评分](score_permit_view.py)

| 冻结对照 | 原普通输入 | 候选普通输入 |
| --- | --- | --- |
| 仅余最后一份许可 | 1，两个后端均可用 | 1，两个后端均可用。实际派送一次，结算后余量 0，再请求被拒 |
| 冻结后用尽 DeepSeek 份额 | 3，两个后端均可用 | 总量未知，DeepSeek 未知，Codex 可用 |
| 采样时前次请求未结算 | 2，两个后端均不可用 | 2，两个后端均未知 |
| 花费后重新采样 | 2，DeepSeek 不可用，Codex 可用 | 2，DeepSeek 不可用，Codex 可用 |
| 总额度降低但两后端仍有余量 | 3，两个后端均可用 | 总量未知，两个后端均可用 |

运行变更 `acab80537bfd0f6fd4c7e07ddd40406b7e615ded` 在编译时按现有 Journal 计算的记账结果逐项核对，保留仍成立的值，把已经失效的计数和后端许可标为未知。用于第一次呈现的核验只从比较视图中排除当前尚未呈现的这笔预约，真实预约及结算依旧计入额度。已经呈现的原输入继续由签名清单保留与重放。两个固定检出采用相同实验代码，基线 `d12e6e3c7283d1c97a46e195484914fb57773d90` 通过 2/5，统一候选 `ae0f862dcffa74db01212effc0ffd9c53e54c559` 通过 5/5。五组均发布并独立读回一次，无重复效果，终止后无额外调用。 [原始呈现、签名读回与评分](permit-view-evidence/)

首版未为最后一份许可的固定读者绑定后端，另一次传给文件观察器的值为数组。修订沿用原生会话绑定和已支持的标量文件观察字段，独立读回还核对文件摘要。冻结组别与阈值保持原值，原失败与核验记录随包保留。改写后端状态、额度、文件摘要或停止状态的四份反例均被评分器拒绝。 [前置失败和反例](permit-view-evidence/)

旧后端健康视图 5/5、双时钟建议 4/4、金额调节 5/5、H02 温冷视图和账本 9/9。自我模型 16/16、固定公开 NI-5 同循环 3/3、持续原生 7/7，后三组与上一候选的归一化效果匹配。回归检出 `acab80537bfd0f6fd4c7e07ddd40406b7e615ded` 与最终检出之间只有实验观察器及评分代码差异。30 项公开输入和九项依赖均已核对。 [轨迹与资源账](permit-view-evidence/)

本轮使用本地固定替身和原生文件效果，外部模型调用及新增费用均为零。正式 A–E／CWM、真实模型决策收益、实际跨宿主和七天迁移依各自台账。

## 复建

在固定完整检出的 `contrib/pisces-h01` 使用 Python 3.12.14、断网命名空间和私有 272 MiB tmpfs。 `OUT` 指向新的可写目录，先运行冻结五组，再独立评分。 [已固定的联合与持续原生复建说明](CURRENT-JOINT-RECHECK.zh.md)

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.permit_view_trials
python3 -B -m experiments.self_model.score_permit_view "$PISCES_SELF_TRACE"
```
