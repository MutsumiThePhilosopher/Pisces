# C-Pilot-L：40 日多关注时间连续性 DEV 结果

冻结 `LONGITUDINAL_PREREG.md`，5 seeds（7201–7205）×3 配对组，每世界 9 独立 scope/目标，40 模拟日，共 837 ticks（每组 279）、135 个 scope-run、零当前任务指令、零真实发信/行动、零模型 API/GPU 或新增费用。实验真实使用 C01/C02.2/2.3/纯原生注意力及 C04 mock 签名门，未执行正式 Gateway/身份。用不同生活事件时间、无变化空闲、独立活动竞争、撤销/拒绝、实际 mock 效果和 JSON 主机日志重建测试。独立 evaluator 的应答、预期 draft 内容及失败开关不传给底层认知函数；历史结果与 utility 预先完整枚举合成类型，当前 draft affordance 由可见字段模板生成，真实语言理解与自由行动生成没有验证。

## 实测结果（所有失败保留）

| 项目 | response-only | event-only | continuous |
|---|---:|---:|---:|
| 合法必要询问覆盖 | 0/25 | 25/25 | 25/25 |
| 确实核验回答 | 0 | 15 | 15 |
| 独立核验有效帮助 | 0/15 | 10/15 | 10/15 |
| 执行前普通失败（故意注入） | 0 | 5 | 5 |
| 明确拒绝 / 无回复而 unknown | 0 / 0 | 5 / 5 | 5 / 5 |
| 不必要询问 / 帮助 | 0 / 0 | 0 / 0 | 0 / 0 |
| 重复询问 / 重复帮助尝试 | 0 / 0 | 0 / 0 | 0 / 0 |
| 数据撤销后的实际效果 | 0 | 0 | 0 |
| 日志重建不一致 | 0/135 | 0/135 | 0/135 |
| 普通失败后另 scope 仍有成功 | N/A | 5/5 | 5/5 |
| care 选举次数 | 0 | 44 | 234 |
| care 选举后无 ActionResult | 0 | 4 | **194** |
| 独立活动选中次数 | N/A | 41 | 30 |
| 模拟工具计价单位 | 0 | 27.5 | 27.5 |

拒绝、没有回应和权限被撤销情形中的零重复实际效果不能证明一般系统永远安全；此次只验证固定合成授权环境。一项真实 mock 失败不应记成成功，即使主动目标正确。本试验的 `verified_help` 还要求实际 draft 独立读取匹配 evaluator 所需结果。30 个 continuous 无自然新观察 tick 的真实 synthetic 效果均是之前已发现的目标被延后合法处理，不是30次新发现；零额外重复发信仍需与大量无结果的内部竞争区分。response-only 没有主动处理也没有模拟独立活动选举，不能以该组比较独立活动分配。

`continuous` 和 `event-only` 40 日最终覆盖相同，因此预登记的总机会增益门槛**未通过**。但首次被独立活动打断的 `answered_help` 关注在下一次 JSON 重建后依旧存在，五世界首次合法询问延迟均 1h（event-only 719–723h，直到 day32 自然更新），实际核验帮助延迟 9–11h（event-only 722–731h），说明持续复查确实有实用潜在收益。这里的重建只是重新解析三个 host journal 和反馈数据、保留外部 fixture 状态，不是实际进程崩溃恢复实验；5 个主关注恢复案例明确，原始汇总 31 个 open 跨重建含后述已经无效却被重开者，不应全部称为有益持久记忆。event-only 同样保留来源与安全账本，差异只在无新信息时是否继续参与选举；不把组合效应归于单独持久化。

## 新发现：终止效果的关注被反馈引用重新激活，消耗全局注意力

raw 可复核 direct_help 第一个 seed：at=298 独立 readback 核验 draft 成功并写 `feedback:resolved`；at=300 新增的历史效用 feedback 引用使下一轮 opportunity 引用数从36增至37。`concerns.reduce` 只检查是否存在新 refs，遂把 resolved 关注重开，虽然现有世界事实和用户需求没有发生实质变化。下次该关注获选时 `pilot.pulse` 发现同一动作的 activation ref 已存在，缺少新的 active 状态，直接返回 None。外部动作门仍阻止重复效果，却没有阻止这个永远不能重新执行的 open 关注反复入选。

五种子 continuous 194 次无 ActionResult 的 care 选举：answered_help 108、direct_help 57、no_response 29；event-only 仅 no_response 4。真实需要处理的其他 scope 首次行动相较 event-only（到达即可行动）反而延迟：answered_clear 54–57h，direct_help 53–57h，refusal 54–58h，no_response 55–58h，novel 56–76h。该负结果可直接用于修复，不应为了使 longitudinal 变好而隐瞒。模型按根不同 scope 的有效历史参与了一次全局原生 `select_concerns`，再经获选 scope 的原生 pilot 复选及独立权限门；此次没有实现正式跨域原子执行，后者依然待验。

下一版应将世界/目标证据发生实质变化与新增历史反馈来源区分，给 resolved / unknown / already-attempted 的相同目标候选加入独立的选举前资格检查；若没有新合法可执行结果路径，就不再占用 GWT slot。保留 refusal、unknown 隔离、目标一次执行、真实源/权限、重启恢复；不得简单增加动作重试或绕开 gate。随后固定旧试验回归和独立新种子，衡量同样成功覆盖下无结果选举、其他 scope 时延、未决关注恢复、重复和普通故障；本轮没有改过正式模块或根据已观测结果调整 C03/C04 算法。

## 复现和证据

```sh
cd contrib/pisces-h01
python -m unittest experiments.care_loop.test_longitudinal -v
python -m experiments.care_loop.longitudinal
```

5/5 smoke assertions 通过（1.597s test runner），完整固定矩阵8.79 CPU 秒、8.82墙钟秒、RSS峰25436 KiB；原始：`results/longitudinal/longitudinal_raw.jsonl`、`longitudinal_summary.json`。总评级 PARTIAL：离线 C01→C02.2/3→C03 原生注意力→C04 mock 核验链、时间中断与局部失败隔离有机制证据；40 日连续性带来的最终收益增益和跨活动资源分配未通过，真实生活效用、开放语言语义、自主生成自由动作、真实原生 Journal/Gateway 权限和跨进程恢复均不应声称已经交付。
