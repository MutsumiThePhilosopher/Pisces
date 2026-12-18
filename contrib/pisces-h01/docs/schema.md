# H01 事件与数据合同

生效版本见 [包常量](../pisces_h01/__init__.py)。本文中的时刻均为 UTC 整数毫秒。入口是原生 `bin/traj append`，已有步骤及 blob 都保留。查询由 SQLite 投影提供。控制目录另存运行配置、认证材料与预算闸门，后两者永远不从认知历史恢复或续期。

## 事件、时间和认证

| 层 | 要求 | 代码 |
|---|---|---|
| 原生 | `step_id`、`type`、原生 ISO 时间 `ts`。根 ID 是首条 `trajectory` 的 ID。接纳原生字段的事实只表明该步骤在轨迹里。 | [adapter.py](../pisces_h01/adapter.py) |
| 提案 | `type=h01.request`、`schema=pisces.h01.request/1`、`source=monolith`、`root`、`op`、`data`、`refs`。客户端可提供幂等请求 UUID，重用同一 ID 必须有相同内容。沙箱把真实 run 引用放在最前。 | [events.py](../pisces_h01/events.py)、[execute.py](../sandbox/execute.py) |
| 事件 | `type=h01`、`source=pisces-h01`、`step_id=event_id`、原生 `ts`、`seal` 和下列被签字段。受信发布不继承调用者的 `run_id`。 | [runtime.py](../pisces_h01/runtime.py) |

签名是控制目录独有的 32 字节密钥对规范 JSON 的 HMAC-SHA-256。规范化使用 UTF-8、键排序、无额外空白、非 ASCII 原字、拒绝 NaN 和 Infinity。签名不包括原生追加的 `ts`。敏感内容在签名前拒绝，原生日志另有自己的脱敏器。若写入时内容被改，签名验证失败。不要把此机制当作对抗拥有宿主机写权限者的完整防篡改系统。

| 被签字段 | 语义 |
|---|---|
| `schema`、`algorithm`、`config_hash`、`limits` | `pisces.h01.event/1`、`h01/2`、配置 SHA-256、重放所需的 `revision` 与 `rule_work_limit`。早期试验 `h01/1` 的旧投影拒绝混用。 |
| `identity_id`、`branch_id`、`mode` | 根 UUID、分支 UUID、`actual` 或 `simulation`。根、已核实的真实子运行、假想分支分开处理。 |
| `event_id`、`causal_refs` | UUID，1–192 个互异前因，禁止自引。普通观测新建 ID，提案回执由请求 ID 确定，推导事件由来源、类别和负载确定。 |
| `occurred_at`、`observed_at` | 发生和观测时间，前者不得晚于后者。签收登记时刻由运行时取值。迟到只能追加判定。 |
| `producer`、`kind`、`payload` | 固定来源词表、带 `h01.` 前缀的类别、该类别的结构化对象。签名体小于 128 KiB。 |

`model` 只允许提案的回执。`observer` 记录探针、遥测与时钟。`operator` 管理规则、证据、授权、分支和拒绝回执。`engine` 发布认识、预测及问题的变化。`selector` 记录选入、呈现和提前唤醒。完整白名单在 `events.KINDS`。模型无法从提案填写运行时签名、时间、分支实际性、预算或观测来源。模拟提案可以引用已经绑定为假想的分支。

[存储内核](../pisces_h01/store.py) 在单写锁下，按原文件顺序索引 ID、偏移、行摘要和因果依赖。投影变化与游标一同事务提交。因果前件迟到会进入等待表，同键不同行会产生故障。派生记录先确定性登记，发布前再消费已经在轨迹中的回执。崩溃后使用 `sync`，先查原日志再处理尚未发布的记录。遇到半行、源文件变化、模糊定位或算法不符会拒绝，不会自动截断、重写、外发或修改旧版本。`replay` 只消费已有行，不调用模型、不探测当前文件、不执行原动作，也不补发事件。

原生 `fork` / `merge` 不构成授权。绑定需要验证根、分叉记录、子轨迹头和分段原文。实际子分支按分支作用域保留，假想结果只在模拟记录中出现。`action` 只证明有行动声明，只有符合匹配器的后续观测才能证明预测结果。

## World、Belief 与修正

- 实体由 `id,kind,label,scope?` 描述。账号、消息、运行时对象及其保留前缀不能由模型新建。别名含 `entity,alias,namespace` 和可选有效期，允许歧义。操作者的同类实体映射可以撤销，不改写历史参数，也不合并账号或消息。
- 谓词由 `name,types,version?,policy?` 描述，版本由 1 顺次增加，内建签名受保护。1–16 个参数可用 `entity, text, integer, number, boolean, any`。实体引用是 `{"entity":"id"}`，数值限于有限 JSON 安全范围。`open` 允许多值，`exclusive_last` 表示同一前缀在重合时间内末值互斥。
- 命题 `prop` 包含 `predicate,args` 和可选的 `version,scope,perspective,valid_from,valid_to`。缺省为 1、`world`、`self`、0、2^53−1，区间左闭右开。命题 ID 由规范化后的完整结构确定，极性独立。精确查询针对一个区间。查询时加 `at` 可看某一时刻，禁止同时传入区间。`latest:world` 保存最新可用数字状态，旧读数保留出处与失效历史。
- 证据保留主体、来源类、原始依据、证据 ID、事件、极性、有效性和撤回引用。不同来源的启发权重为仪器 1.0、外部陈述 0.6、文档主张 0.5、模型有据推断至多 0.3、无据假设及反事实 0。同一原始依据取最大贡献，重复转述不会增加独立依据数。权重不代表后验概率。
- `claim` 为扩张，`withdraw` 收缩，`revise` 原子撤旧加新。模型仅能撤回自己的有效支持。`grounds` 最多 6 个已有命题 ID，须有确定支持、同语境同主体并覆盖结论区间。模型不能用它们伪造探针、账号归属或消息事实。

| 正支持 | 反支持 | 查询结果 |
|---|---|---|
| 有 | 无 | `supported` |
| 无 | 有 | `refuted` |
| 两方都有或存时态重合的互斥冲突 | 保留双方依据 | `contested` |
| 无 | 无 | `unknown` |

有重叠争议时可按时间点再查。未登记谓词的查询可以返回未知，对其写入需先声明类型。支持和反支持同时存在时不作逻辑爆炸。

[规则](../pisces_h01/logic.py) 采用有限、有类型、无函数项的 Horn 子集，内建类继承。每条规则由操作者提供 `id,version,reason,body,head`。1–6 个前提，变量写作 `{"var":"x"}`，结论变量须被前提约束，最多 128 条活动的自定义规则。`polarity:false` 表示显式负文字。推导取适用时间交集，按作用域、视角和谓词组件重新从有根证据出发传播。撤销时失去依据的环不能自持，其他独立依据仍可支持。工作量超限将 `incomplete` 置真，禁止把此时的缺失当确定否定。[解释](../pisces_h01/belief.py) 保留版本、证明边和撤回依据，图展开默认上限 64 个结点，截断可见。该机制不能对任意自然语言执行完整 AGM 或完备一阶推理。

## Predict 与客观计分

[登记器](../pisces_h01/predict.py) 接收 `target,outcomes,probabilities`，以及二选一的 `horizon_ms` 或 `horizon:{start,deadline}`。相对窗口从受信签收时刻加 1 ms 开始，截止于签收时间加给定毫秒数，最长 31 天。观测窗口两端都包含，必须晚于签收。概率为 2–16 项、同样多的互异标签、范围 [0,1]、总和容差 10^−9。数字状态和资源的标签固定为 `["yes","no"]`。登记后概率、条件、截止、覆盖要求、宽限、评分参数和依据版本都锁定。

| `target.matcher` | 其余字段 | 观测和覆盖合同 |
|---|---|---|
| `event/v1` | `topic,object,value?,instance?` | `event_or_interval`。有 `value` 时问是或否，否则按实际类别匹配。重复流里的另一个值不能证明整窗缺失。唯一实例由 UUID 指定，在已观测后申请登记会被拒。 |
| `file/v1` | `object,test` | `confirmed_probe`。相对批准探针根目录的路径。`exists` 看存在，`sha256` 加 `equals`，`field` 加 `field,equals`，仅顶层 JSON 标量。 |
| `resource/v1` | `object,op,threshold` | `measured`。比较 `lt,le,gt,ge,eq`，指标在 [probes.METRICS](../pisces_h01/probes.py)。没有可用读数时缺测。 |
| `qualitative` | `hypothesis` | `none`。只可再带 `belief_refs`，不进入客观指标。 |

`condition_refs` 和 `belief_refs` 各最多 8 项。条件可以是已记录的根轨迹行动或命题。检查观测发生时且本次观测前的认识版本。未知、争议或不完备都不能满足条件。原子依据保留登记时的修正 ID。探针目录逐层以 `O_NOFOLLOW` 打开，拒绝链接、设备、管道、越界、敏感路径和超限文件。读取前后核对 inode、设备、大小、链接数和时戳。只返回摘要、存在性及获准字段，绝不解释代码。

- `pending` 等待观测，符合条件且唯一最高概率命中为 `verified`，其他有可判定实际结果的情形为 `contradicted`，包括最高概率并列。`inapplicable` 表示条件不成立。`expired_unobserved` 表示缺测、缺覆盖或条件未决。还有 `cancelled`、`qualitative`、`invalid`。
- 只有同一来源的观测连续覆盖目标的整个预测窗、且条件持续适用，才能使用缺失结果 `no` 或 `absent`。默认截止后宽限 30 秒，合规迟到会追加判定。唯一实例若证实在登记前发生，即使迟于宽限才发现也转为 `invalid`。历史保留，当前统计剔除。
- 二元 Brier 为第一项概率与实际指示值之差的平方。多类为全部类别平方误差之和。惊奇取 `−ln(max(epsilon,实际类别概率))`。按匹配器及二元或多类分组，覆盖率分母为可计分数加到期缺测数，分子仅计已判定的符合条件样本。按类别和概率十分位报告预测与观测频率。预测错误会留下原预测、观测、适用依据和可追踪问题。

## 选择、经历与关系

[候选](../pisces_h01/candidates.py) 和 [选择回执](../pisces_h01/attention.py) 记录输入水位、来源、评分分项、冷却、预算排除和块的 SHA-256。估算 token 数使用 UTF-8 字节数除以 3 向上取整。选入与真实呈现分开。只有在原生 run 的 prompt 中找到相符的块才记录呈现，测试另在 provider 输入处逐字比对。候选中的 UUID 可以省略连字符，CLI 只在引用字段恢复，普通命题参数保持原样。后续尝试、暂缓、拒绝和运行结果按引用追溯。

[经历和关系](../pisces_h01/experience.py) 保留原步骤、主题、目标、参与者、时间和当时的认识版本。消息需先经操作者认证，账号、消息和 `person_hypothesis` 分开。明确偏好和承诺须能在原文中找到。自述用陈述类证据，模型联想仍为假说。可见性撤销会关闭相关证据并隔离该 H01 投影。原始共享轨迹仍然存在，不能用投影过滤承诺多人隐私。

## 个人资料与时段的新增字段

`h01.library.offered` 是运行时操作方绑定的事件。`edition` 从 1 单调增加，`first` 仅首版为真，`draft` 保存篇幅、页数和正文散列，`sources` 对每项公开快照保存固定来源、抓取时间和内容散列。后续呈现因果引用上一版本，禁止更换稿件。`dialog=true` 只表示关闭授权之后的一次人工输入，此时不引入新的网络材料。事件描述材料可用性，不能为其中人物、报道或观点提供事实证明。

[公开报告事件](../pisces_h01/snapshots.py)使用 `sources[].digest` 校验含抓取时刻的完整规范化 JSON。新增的可选 `content_hash` 仅覆盖 `{samples: …}` 或 `{articles: …}`，包含样本或摘要自己的时间、数值、顺序及已公开的短文本。前后两版元数据都具备此字段时，才可比较相同来源。无新数据、来源中断、旧格式、抓取时间相同或回退不生成结果，也不签发缺失证明。连续测量通过现有 `h01.observation.recorded` 表示，`event/v1`、`topic=web.snapshot.v1`、`object=来源键`、`value=changed|same`。事件时间绑定后一次抓取时间，观测时间由受信运行时核准，两个版本引用按时序保留。幂等实例由两个原始事件 ID 和来源键固定。重放只读取轨迹，核对器根据两版描述重新计算应有的观测，不读取私人文档。旧程序不能识别新增字段，应保留之前的检查点以便回滚。

`h01.attention.selected` 在有材料时携带 `library_ref`、`draft_opening`。沿 `h01.attention.presented` 找到原生运行、提示和块散列，验证实际进入请求的版本，不能从中推出完整阅读或采纳。附件内容与源文件是受限载荷，重放只处理事件，无权联网、取新文件或生成回复。

`grant`、`turn-*`、`pulse-*.json` 和 `dialog-*.json` 只记录操作者授权、独占预留、执行结算和受控接续。它们不传递模型内容或新信念。[核对器](../sandbox/night_review.py) 逐代核对原生 `trajectory.jsonl` 和 `usage/llm.jsonl` 前缀。工作区、原生记忆和材料在检查点内保存，投影数据库在恢复时重新构造。旧预算始终暂停。完整、部分、失败及未计量的定义见[操作指南](night.md)。
