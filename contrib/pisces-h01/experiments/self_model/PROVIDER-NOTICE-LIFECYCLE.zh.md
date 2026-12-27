# PS-27｜后端建议的首次呈现与历史保留

旧版在后端健康建议已呈现后，再用当下健康证据检查同一请求的文件动作。如果拒绝回执失效，模型请求仍会结算为完成，合法文件动作却被拒绝。运行补丁 `23b723a4ab7ee13ab2df1f9bded7c56ebce611fb` 让后端建议复用现有的首次呈现边界。已呈现的建议作为原请求的签名历史继续验证，后续请求和 H03 调度仍校验当前健康依据。

| 原生场景 | 旧版实际结果 | 候选实际结果 |
| --- | --- | --- |
| 健康证据持续有效 | 一次正常呈现和文件发布 | 一次正常呈现和签名读回 |
| 证据在预约后、首次呈现前失效 | 旧预约零发送撤回，普通重派发布一次 | 同样撤回并发布一次，新请求没有携带旧建议 |
| 已呈现，底层回执随后过期 | 请求完成结算，零文件动作 | 原请求发布一次，独立签名读回 |
| 已呈现，建议随后从 H03 退出 | 请求完成结算，零文件动作 | 原请求发布一次，独立签名读回 |
| 已呈现，按读者签名发布的建议随后退出 | 请求完成结算，零文件动作 | 原请求发布一次，独立签名读回 |

协议预先设置证据窗口 2,000 ms、投影点 1,400 ms，以及在指定阶段推进 750 ms。回执过期时 H02 的当前健康判断为未知。两种载体均核对原签名 H02 父引用、实际呈现、撤权优先及 Journal 重放。候选五组各发布一次，过期未发送的那份预约撤回且零动作。外部模型调用和新增费用为零。

冻结基线的首次运行暴露了夹具把可缺席的 `presented` 字段当成必有字段，以及通用卡片坐标与 H02 来源坐标混用。修正读取方式后重新跑相同判据，四组基线 2/4，候选 4/4。补充按读者签名发布分支后，覆盖五组的基线评分 2/5，独立 Git bundle `bc6fcee3ac1e3117dfed1bd83a42cab11bf0b323` 为 5/5。四份计分反例修改来源、调用数、已呈现效果或已退役状态，均被拒绝。 [原始收据、旧夹具失败及独立评分](provider-notice-lifecycle-evidence/)

相关宿主视图、后端建议、健康时效工程回归 19/19。模型服务帧和时钟受控，原生 Broker、文件执行和观察者签名是本地实测。正式 A–E／CWM、真实模型收益、物理跨机、真实私有恢复及七天沿用原台账。

从 `contrib/pisces-h01` 用锁定 Python 3.12.14 和断网命名空间运行。`PISCES_SELF_TRACE` 指向独立输出。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
"$PYTHON" -B tests/reap.py "$PYTHON" -B -m unittest -v experiments.self_model.provider_notice_lifecycle_trials
"$PYTHON" -B -m experiments.self_model.score_provider_notice_lifecycle "$PISCES_SELF_TRACE"
```
