# H01 命令行合同

以下路径以 `contrib/pisces-h01` 为根。模型在隔离 Bash 里只能使用 `pisces-h01` 的查询和提案。操作端使用 `bin/pisces-h01` 和 `admin/headlong-h01-control`，并明确指定绝对路径 `HEADLONG_H01_CONTROL`。不要在正式身份上试例子。可以从[完整示例脚本](../examples/offline.sh)开始，或在一个新目录内逐段执行本文命令。

## 从空目录开始

使用普通用户。输入为一个 UTF-8 JSON 对象，大小上限 16 KiB，时间为 UTC 毫秒。禁用重复键、非有限数和未声明字段。参数中的 ID 可用带连字符的 UUID 或紧凑十六进制，命题的文本参数不会被改写。每次调用读到 EOF，结构化成功结果在标准输出，失败码在标准错误的 `error` 字段。帮助输出为文本。

```bash
set -euo pipefail
umask 077
lab=admin/headlong-h01-lab
op=admin/headlong-h01-control
cli=bin/pisces-h01
"$lab" preflight
parent=$(mktemp -d)
d=$parent/data
"$lab" init "$d"
export HEADLONG_H01_CONTROL="$d/private"
"$cli" status
printf '%s\n' '{"max_calls":8,"max_seconds":1200,"max_output":1024}' | "$op" offline-budget
"$op" enable
"$op" sync
"$cli" doctor
```

| 命令 | 输入与结果 | 核验 |
|---|---|---|
| `status` | 只读。版本、开关、身份、投影水位、预算、积压、故障和最近遥测。投影不存在时返回 `absent`。沙箱视图不暴露私有闸门。 | [test_cli.py](../tests/test_cli.py) |
| `doctor` | 只读。依赖、完整性、源长度、重放摘要、隔离能力和授权状态。`ok` 表示所列检查通过，`runtime_ready` 另查当前实验室能否执行，`live_ready` 是本机隔离条件。不会尝试登录、发消息或启动模型。 | [test_release.py](../tests/test_release.py) |
| `world propose` | `op` 为 `entity / alias / predicate / claim`，参数置于 `data`。返回请求 ID、签收事件 ID 与操作。 | [test_world.py](../tests/test_world.py) |
| `world query` | 输入 `prop`，可选 `at`。也可以输入 `entity`、别名等对象查询。返回状态、证据与反证。 | [test_world.py](../tests/test_world.py) |
| `belief explain UUID` | 命题 ID。查看证明、冲突、版本、撤回与不完备状态。 | [test_cli.py](../tests/test_cli.py) |
| `belief revise` | `op` 为 `claim / revise / withdraw`，只能收回自己的有效支持。 | [test_world.py](../tests/test_world.py) |
| `predict register` | 事前提案。使用下文示例或 `{"op":"register","refs":[…],"data":{…}}`。回执中的 `id` 为预测 ID。 | [test_prediction.py](../tests/test_prediction.py) |
| `predict list [STATE]` | 返回 `predictions / counts / metrics`。状态参数过滤明细，统计保持整体口径。 | [test_prediction.py](../tests/test_prediction.py) |
| `predict cancel` | 输入 `prediction,reason`。追加撤销，不改登记记录。 | [test_prediction.py](../tests/test_prediction.py) |
| `episode link / episode query` | 链接输入 `steps,topics`，可选 `goals,belief_refs,links`。查询体可空，可选 `id,topic,step,account,original`，读取原文须指定 ID 或步骤。 | [test_experience.py](../tests/test_experience.py) |
| `relation propose / relation query ACCOUNT` | 参照已认证的消息提出 `preference / unknown / commitment / referent / withdraw`。账号查询保留假设与授权的差别。 | [test_experience.py](../tests/test_experience.py) |
| `inspect context [SELECTION]` | 读出候选的来源、评分分项、冷却、选中或落选原因、块摘要与实际 prompt、run、receipt。回执为空不能视为送达。 | [test_dispatch.py](../tests/test_dispatch.py) |
| `attention respond` | 输入 `selection,candidate,decision,reason`。可尝试、暂缓、拒绝或休息。回执必须引用真实选择，不强制使用。 | [test_attention.py](../tests/test_attention.py) |
| `imagine` | 输入 `hypothesis`，可选已绑定的模拟 `branch`。结果不成为实际观测。 | [test_store.py](../tests/test_store.py) |
| `receipt REQUEST` | 查询提案状态。请求键相同且内容相同可重入，内容不同拒绝。 | [test_cli.py](../tests/test_cli.py) |
| `replay [NEW_FILENAME]` | 仅操作者可用。默认在内存重放。文件名必须是控制目录下的新文件名，拒绝路径越界、覆盖和替换当前投影。 | [test_store.py](../tests/test_store.py) |

## 试一条可撤回的认识

此处刻意使用没有支持链的猜想。即使模型提出了 `blue`，命题也保持 `unknown`。查询返回的 `atom` 用于解释，提案回执的 `id` 用于撤回。

```bash
printf '%s\n' '{"op":"entity","data":{"id":"material","kind":"object","label":"Sample"}}' | "$cli" world propose
printf '%s\n' '{"op":"predicate","data":{"name":"hue","types":["entity","text"]}}' | "$cli" world propose
query='{"prop":{"predicate":"hue","args":[{"entity":"material"},"blue"]}}'
claim='{"op":"claim","data":{"prop":{"predicate":"hue","args":[{"entity":"material"},"blue"]},"reason":"a provisional guess"}}'
evidence=$(printf '%s\n' "$claim" | "$cli" world propose | jq -er .id)
atom=$(printf '%s\n' "$query" | "$cli" world query | jq -er 'select(.status=="unknown") | .atom')
"$cli" belief explain "$atom"
jq -nc --arg id "$evidence" '{op:"withdraw",data:{withdraw:[$id],reason:"no reliable reading"}}' | "$cli" belief revise
```

## 先登记，后观察

将真实文件变更交给操作者的探针核实。CLI 提案不能指定来源、时间、身份或观测内容。在这个测试中，事先给文件存在的概率为 0.15。实际存在时二元 Brier 为 0.7225。

```bash
printf '%s\n' '{"target":{"matcher":"file/v1","object":"report.txt","test":"exists"},"outcomes":["yes","no"],"probabilities":[0.15,0.85],"horizon_ms":60000}' | "$cli" predict register
printf 'local output\n' >"$d/ids/testfish/workdir/h01/report.txt"
reading=$(printf '%s\n' '{"path":"report.txt"}' | "$op" probe | jq -er .id)
"$cli" predict list contradicted
episode=$(jq -nc --arg id "$reading" '{steps:[$id],topics:["report"]}' | "$cli" episode link | jq -er .id)
jq -nc --arg id "$episode" '{id:$id,original:true}' | "$cli" episode query
printf '%s\n' '{"hypothesis":"The next report may be missing."}' | "$cli" imagine
"$lab" step "$d"
"$cli" inspect context
"$cli" doctor
"$cli" replay independent.sqlite
"$op" pause
"$op" disable
"$cli" status
```

照录此例只能检验流程。完整的下一次工具选择和后续真实探测见 [T08](../tests/test_dispatch.py)。

## 操作端与配置

`headlong-h01-control init NEW_CONTROL_DIR IDENTITY_DIR ROOT_UUID` 绑定既有**隔离测试**根轨迹，不适用于真人历史迁移。实验室初始化命令已经做了这件事，不能再次初始化同一目录。`enable / disable` 控制扩展，`pause / resume` 控制既有预算，恢复不会重置额度或到期时间。`sync` 收敛投影，`tick` 追加时钟判定，`sample` 读取当前遥测。所有时间由受信进程签收。帮助与实际格式见 [admin.py](../pisces_h01/admin.py)。

| 操作端子命令 | stdin JSON 字段 |
|---|---|
| `offline-budget` | `max_calls,max_seconds,max_output`，离线预算新建一次 |
| `configure` | 下列设置的子集。未列参数见 [config.py](../pisces_h01/config.py) |
| `probe / resource` | 文件用 `path,field?,refs?`，资源用 `metric,refs?` |
| `signal / coverage` | 前者用 `topic,obj,outcome,refs?,occurred_at?,branch?,instance?`。后者用 `topic,obj,start,end,refs`，必须由监测责任人确认整段覆盖 |
| `report / contract` | 陈述用 `prop,ref,source_id,reason,polarity?,source_class?,withdraw?`。撤回用 `ids,reason` |
| `rule / mapping` | 规则用 `id,version,body,head,reason`。映射用 `source,target,reason` 或 `undo,reason` |
| `bind / attest` | 分支用 `fork,mode`。账号用 `step,network,handle`，必须先核实原生消息来源 |
| `statement / authority` | 前者引用已认证消息。后者用 `account,visible,contact,reason`。撤销可见性会隔离整个共享身份，禁止向模型继续暴露该历史 |

默认设置摘录包括以下值。

```json
{"h01_enabled":false,"context_max_candidates":6,"context_token_budget":1200,"work_items_per_cycle":128,"rule_work_limit":4096,"issue_cooldown_seconds":300,"max_extra_wakes_per_minute":2,"prediction_late_grace_seconds":30,"model_extraction_enabled":false,"external_delivery_enabled":false,"budget_policy":"operator_required_for_live_model"}
```

`revision` 或 `probe_dir` 在投影创建后不能切换。`model_extraction_enabled=true` 会被拒绝，开放提案通过模型的 Bash 标准输入实现。没有逐字自然语言自动事实抽取器。配置目录需归当前受信用户所有，权限 0700，普通文件 0600。控制工具和密钥不挂载到模型环境。

| 退出码 | 含义 |
|---|---|
| 0 | 查询成功或提案已接纳，仍要检查返回的状态、可信度和覆盖 |
| 2 | 用法、字段、来源、权限、分支、重复或策略拒绝 |
| 3 | 配置、文件、投影完整性、依赖或诊断失败 |
| 75 | 写锁繁忙或有限队列未清空。先 `sync` 再查原请求，禁止盲目重复外部动作 |

这些码对应 [cli.run](../pisces_h01/cli.py)。部署包装器另有返回码，模型适配器拒绝为 77，受限会话失败为 4。运行、停止和回滚见[操作指南](operations.md)。

## 限时个人槽与官方客户端

[限时运行](night.md) 列出 `deploy/pisces-night`、`deploy/pisces-wake`、`deploy/pisces-review`、`deploy/local-run --offline-dialog` 的可执行命令、状态、退出码、停止方法和独立授权要求。模型端仅在个人工作区增加 `shelf`、`files` 和 `web`，均以 `pisces-h01` 为前缀。`web read` 只取已获授权的定点快照，不能接受任意 URL 或发送正文。`web list` 列出本版可用来源，`web compare SOURCE [EDITION]` 对照相邻两版，`web find WORD` 只检查本地已取得的公开新闻摘要。三者不联网。

[扫码工具](qq.md) 由管理员在私有前台终端调用。`--check-profile` 和 `--check` 只输出状态，不显示二维码。登录界面的 `transition` 不授予数字账号或外发权限。它与 `admin/headlong-h01-qq` 的签名网关检验分别工作。

## 连续运行与单人 Slack

`deploy/pisces-focus --brief SLOT` 给出连续运行当前状态，`--timeline` 给出已封存的每轮开始、结束、共享额度、工具退出、token 与公开网页计数。`--status` 保留短 JSON。`deploy/pisces-review --verify SLOT` 对照全部已提交检查点、账本和事件，用于轮间或结束后复核。两项读取的时段范围不同。

[Slack 操作命令](slack.md)在操作端单独部署。模型没有这些命令的权限。真实回复、单条自选短讯、撤销、配对和只读检查分开。外发开关的默认值仍为关闭。
