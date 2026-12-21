# 单个身份怎样使用两个后端

本页对应持续认知与调度 v1.1 的受控路径。仅供单用户、固定身份、有截止时间的观察或离线实验。原生默认关闭。旧的 [H01 机制](tracking.md)、[协议基线](../migration/M0.md) 及 [逐项证据](dual-verification.md) 分开记录。B01–B05 真实行为实验与长程自主性没有因此通过。

## 收到私聊之后

1. 同一个身份持有一条 Headlong 正式轨迹、一把控制锁。控制端 `sandbox/period_controller.py` 将 `Host`、`Gateway`、`Paired` 和 `cognitiond` 绑定到同一授权。原生 Monolith 仍走 dispatcher、shellm 和工具。Responder 负责即时答复，可先答、分条或在新证据到来后补答。主动联系须另有配额。发给谁、时间、次数、是否允许读取外网均由控制面限制。两个模型不能直接调用 Slack。
2. 身份已绑定的私聊在轮中也可到达。收件线程推进游标，编辑与删除使旧版本失效。活跃计算槽数量为一。当前请求已经提交时，新消息不能改写它。回复在下一次可分配许可时竞争优先权。查收、开始生成、提交、收到平台回执、原文进入后续请求是五个不同事件。长工具可以与另一项计算重叠。不能保证秒回。
3. 配对模式的 `continuity/sessions.py` 默认给临时 Terra 会话分配回复和辅助工作。只有由控制器明确选定的自主线程可以建立 Flash 工具会话，已绑定的线程保留后端亲和性。追加研究与个人资料不会自动切给另一家模型。没有按内容猜角色、静默跨后端重试或无限接管。
4. `feedback.py` 回读原始聊天步和投递凭证，校验账号、方向、正文摘要、对应触发步与交付状态。只允许当前有效版本，最多三组，按容量进入 `context.py` 的 `paired_feedback`。相同输入已有原话时会标记已在增量中。未投递的草稿不能冒充已发送的正文。只有完整入选且模型请求实际呈现才记访问回执。同一段内可多次看到。跨相邻正常封存段时，`period_echo.py` 只接续同一前台授权、同一配对人、尚未呈现且已核验的消息。不能跨故障任意重播聊天。
5. 在配对的单用户双后端时段，可在原生沙箱执行 `continuity conversation`，无需参数或输入。它按需读回同一配对最近三组仍有效且已有终态的私聊。返回的 `exchanges` 按新到旧排列，`parts[].state` 中只有 `sent` 代表正式发送成功。`skipped` 没有发出，`unknown` 不能确定，二者都不得自动重发。`simulated` 仅用于隔离测试。超长内容标明省略，配对校验或访问域不符时拒绝。此操作不增加发送许可，不登记成自动呈现。旧版原生近期轨迹和发送摘要也可能含有正文片段，应结合投递状态阅读。
6. 后端能承接显式工作集、笔记、来源、未决分歧、观测与已确认的答复。收到建议不会授予执行权限。能证明请求包含建议，不能据此断言真实模型决定采纳。模型间不传原生私有推理或凭据。未保存的超限正文不能靠 token 计数复原。控制面可从原轨迹重建投影，无法复原供应商未提供的状态。
6. `journal.py` 在原生轨迹上记录版本、因果引用和状态变化。写入前核对 revision、权限、有效输入及动作读集。模型只能提出动作。在真实发布前检查文件冲突、撤销及最新版本。回执不确定的写入和消息均进入核查，禁止盲目重复。旧工作集及有歧义的备选认识仍保留出处。重放不执行动作、不联系供应商、不发送消息。

`threads.py`、`scheduler.py`、`workspace.py` 与 `association.py` 分别管理线程、焦点租约、有限候选及关联。工作集和广播有界并可消融。计时器推进本身不计新认识。高优先负载、候选数量和服务终态满足假设时的机会界限见 [初始约束](../migration/M0.md)。时间上没有硬实时保证。跨后端迁移需冻结 revision，核对未结记录、工作集和数据域，通过目标试读后才可切换。自动迁移关闭。

## 先在完全隔离的副本复现

在有完整 Git 历史的 Linux 普通用户工作树中，从 `contrib/pisces-h01` 执行。准备 [原生依赖和沙箱](operations.md)，另需 Python 3.12（测试需要 tar 数据过滤器）、Git 历史中的 `94d2c67` 和 `a427be3`。以下示例使用全新临时目录，模拟两家模型和 Slack，用真实 dispatcher、隔离 Bash、封存及回退。示例的存储调整只属于新建的合成目录。保留目录用于核查，切勿把它合并进真实身份。

```bash
set -eu
umask 077
trial=$(mktemp -d)
slot="$trial/synthetic"
printf '%s' 'Two accounts of a flood disagree about the abandoned crossing.' |
    deploy/pisces-night --offline "$slot" --once > "$trial/initial.json"
ctl=deploy/pisces-continuity
for action in preflight shadow extend-archive extend-image offline-long status providers capabilities budget units threads inspect-context inspect-thread inspect-session inspect-unit jobs explain-focus explain-provider migration-report replay check-return return-off; do
    "$ctl" "--$action" "$slot" > "$trial/$action.json"
    printf '%s ok\n' "$action"
done
printf 'trial=%s\n' "$trial"
```

`deploy/pisces-continuity --help` 给出实际参数。成功返回 0，错误用法返回 2，证据不完整、授权失败或报告异常通常返回 4。底层命令也可能返回其他系统错误。检查 JSON 中的 `ok`、`active`、`pending`、`unresolved` 和 `replay_matches`。预检成功只代表符合所检查的前提。报错先核对最近封存与未决项，禁止把未确认的调用当作零。

| 命令组 | 范围与含义 |
|---|---|
| `--preflight`、`--shadow` | 停止时用受保护的副本核对原始轨迹、guard、游标和未决记录。后者另算下一次调度，不发送 |
| `--status` | 当前状态、预留、用量、活跃后端、焦点、消息队列及封存。失败记录允许返回 4 |
| `--units`、`--budget`、`--providers`、`--capabilities` | 最近一次授权的控制端回执。最多展示 64 个近期单元。上一段余额与本段用量分别计算。未验证的高级能力明确降级 |
| `--threads`、`--replay`、`--inspect-thread`、`--inspect-session`、`--inspect-unit`、`--jobs` | 最近经验证的封存，可能落后于在途活动。除前两项外可在 SLOT 之后追加对应 UUID。未封存不代表零活动 |
| `--inspect-context`、`--explain-focus`、`--explain-provider`、`--migration-report` | 支持末尾给出请求号，迁移报告用线程号。只显示来源、时间、边界和选择证据。不能读取正文或改写状态 |

## 正式授权与停止

**本节没有默认启动命令。** 需已安装且通过 `deploy/install --verify --commit "$VERSION" "$RELEASE"` 的只读发行版、原私有槽、systemd 隔离、已授权的个人 ChatGPT 会话和明确绑定的单一 Slack 对端。安装和权限见 [发行流程](operations.md)、[Slack 配对](slack.md)。正式实例用 root 运行已验证发行版的工具，SLOT 只能是受管短名。不要将书稿、聊天记录、令牌、原始会话或 HOME 带入验收副本。

1. 只读检查旧控制器已停，记录正在使用的提交、封存序号、轨迹前缀与已用预算。核对原控制面的 stop / pause、所有守护进程与计时器、末次回执、手工受控备份和可用空间。未结外发、不可确认的远端活动、计费或权限变化必须先解决。换版本前显式批准窗口。用停机状态的 `--preflight`、`--shadow` 核对唯一所有者。
2. 操作者以受保护的标准输入提供完整单次 JSON（最多 2048 字节），例如 `deploy/pisces-continuity --check-terra "$SLOT" < "$TERMS"`。先执行对应的 `--check-*`，在已经获准的时段内才可用完全相同的条件执行一次 `--allow-*`。前者不消费授权。后者可能产生费用与外发。不可安装自动重启策略。旧授权和密钥文件都不能单独激活实例。
3. 私有数据范围、供应商、价格、设备和保留策略必须单独批准。DeepSeek 凭据只在受信且不录屏的私有终端通过 `admin/deepseek-key --install` 安装。`--status` 只核对文件元数据。离线协议演练用 `deploy/deepseek-study --offline`。真实合成验证需新授权和独立 UUID，入口见该工具的 `--help`。正式双后端要求 24 小时内、同意范围内的合成双组真实通过记录。费率摘要固定，使用前校验报价未满 7 天。不得给任意 URL 设置转发。
4. 常规维护请用 `deploy/pisces-continuity --drain-quiet "$SLOT"`。命令只尝试一次。收信、校验或提交在途，近期刚收信、正在回复、工具未完成、待答或回执不明时，返回 `mail_in_progress` 并保留本段。收到新消息或刚完成回复后至少留出 15 秒，也要查看 `--status`。它无法预知仍留在 Slack 尚未取回的消息。需要立即行使停止权时，`--drain "$SLOT"` 停止接收本时段新工作，等待在途工作终结。`--halt "$SLOT"` 请求撤销，仍须查看终态。控制器退出后核对封存、`--replay` 与 `--budget`。限时前台所有者只可在无故障、无未知、无撤销的计划内边界进入下一记录段。时段外不续期。控制器一旦检测到截止，后续墙钟回拨不能使旧的模型许可、控制段或授权时段重新有效。
5. `--check-return "$SLOT"` 检查兼容性和所有回执。在操作者确认交还后执行 `--return-off "$SLOT"`。该操作向控制域写交还证据，保留历史、新的文件、权限、费用和交付事实，只交还给本发行版兼容路径。不得回滚至旧 HOME、用旧二进制绕过加宽限制或同时运行两个控制器。再启动需要独立授权。

### 正式输入合同

所有时间戳 `until` 使用 UTC Unix 秒，身份与封存前缀必须与当次预检严格一致，`id` 是未使用的 UUID。键集完全匹配，额外键拒绝。生产参数必须来自实际回执。以下代码为权威定义和校验器，测试中有完整合成对象。

| 检查与执行后缀 | 数据与约束 |
|---|---|
| `terra` | [period_grant.py](../sandbox/period_grant.py) 的 `pisces.terra.foreground/2`。绑定单人、现有模型、截止、请求与轮次、接收量、静默计时、合并、回复分段、补答、主动组数、公开读取和单槽。示例见 [授权测试](../tests/test_period_grant.py) |
| `dual` | [period_pair.py](../sandbox/period_pair.py)。只能从已核准并封存的前一时段带入其余量、已成功的合成测试、数据域与原截止。没有剩余量不得签发。私有双后端禁用公开读取。仅可按既有单次批准从次数制改为金额制。见 [双后端测试](../tests/test_period_pair.py) |
| `until` | [period_span.py](../sandbox/period_span.py) 的 `pisces.paired.until/1`。精确核对前任授权、guard、封存前缀、派生材料范围、设备摘要、预算与已用量。连续前台最长 16 小时。单段最多 180 个一次性通道、36 轮、3 小时。各段累计使用同一预算与截止，轮间休息 300 秒。见 [跨段测试](../tests/test_period_span.py) |
| `until` 手动接续 | `/2` 要求原段完整 drain，`/3` 只接受旧版一种可证明没有发布的拒绝。包含同一前台授权的准确前任、单次 Flash 上限与存储策略，`/3` 另含完整复核摘要。两者都须新的人为授权和新 id。原故障封存一直保留失败标记。不可用来循环接续。见 [真实旧代码复现](../tests/test_period_review.py) |
| 时钟修复与人工观察 | `/4` 只处理受核验的旧收件时钟故障。经独立授权，已正常排空的 `/4` 可通过 `/5` 一次性延长绝对截止，最多延长 3 小时。收件起点保留，累计窗口最多 16 小时。重新核算全部已用金额、token 和主动外发组数。修复期间后续手动切换用 `/2` 并锁死新截止。遇到未计量、未投递确认、撤权或异常关闭时拒绝接续。详见 [绑定与反例测试](../tests/test_period_review.py) |
| 排空时取消排队 | [`/6`](../sandbox/period_queue.py) 仅处理旧版在排空时误报的单个等待者。签名轨迹必须证明另一条在途请求正常结算，排空后零新提交，全部动作、收件与投递已结清。必须核对两处停止时间、前任身份、已用账、权限及原截止。失败记录保留，不能自动恢复、重发或延长窗口。新版本在原生调用入场前识别正常排空，撤权仍生效。[复现并发场景](../tests/test_queued_drain.py) |

### 即时答复能看到的最近活动

单人配对回复和对应补答使用[近期活动](../pisces_h01/continuity/activity.py)。当前消息优先。随后在可选广播前，从本段选取最多 5 项、双时钟均在 15 分钟内、有成功回执的活动。选入依据和摘要在请求清单 `recent_activity` 中。书名和实际读到的最近一页须与授权版本一致。刚写的文件按发布回执核对版本。显式条目带来源，未完成阅读不会被说成理解。工作内容与引用均是数据。没有新增的模型调用、权限和唤醒。见[跨模型请求实测](../tests/test_recent_activity.py)。

### 往前翻查自己的经历

单次选择不决定可回忆的范围。两种模型在原生 Monolith 中都能使用以下命令。即时回复仍由原生 responder 处理，需要进一步查证时可交回同一身份的 Monolith。实际投递经过配对、版本、预算和回执核验。

```bash
traj tail --full-scan -n 6 --filter type=thought,observation,action,final
continuity experience
continuity conversation
# 把上一页返回的 next 对象送回同一个命令
previous=$(continuity experience)
if jq -e '.next' <<<"$previous" >/dev/null
then
    jq -c '.next' <<<"$previous" | continuity experience
fi
```

`experience` 顺着已验证的事件读取不同线程早期版本的笔记、论据、开放问题和其他显式工作。大记录按字符偏移分片，依次拼接 `fragment` 后解析 JSON 并核对 `record_hash`。`conversation` 每页最多三组同一配对的历史对话与投递结果，已撤销的消息不能经旧版本恢复为可投递输入。用 `traj show ID` 读原条目，用 `mem`、书架和工作目录读相应材料。历史检索不新增投递权。见[接口](../pisces_h01/continuity/recall.py)和[回归](../tests/test_own_history.py)。

对已配对私聊的直接答复、分条和补答，由模型选择怎样叙述，并可引用书稿和自己的记录。直接答复不因连续若干字符重合而拒发。主动外发仍有单独的引用和频率约束。凭据、危险格式、其他收件人和未授权的外部连接仍受控制面约束。无法保证模型自发叙述绝不泄露私事，只适用于已知情的单人场景。本人设备可在单独授权下查看供应商返回的原文，见[观测站的范围和保留方式](../monitor/README.md)。这份显示副本不会发到 Slack 或交给另一模型。

### 上限与故障含义

- 年代较早的 `pisces-night` 与 `pisces-focus` 有不同的授权合同。上述 `until` 模式保留配对范围，Terra 在本地汇总输入与输出，推理已含在输出中。每次冷启动先预留 100 万 token，累计上限 1 亿。Flash 按未命中上界和完整单次输出预留，以缓存命中、未命中和输出按峰价向上取整至微元，累计上限 50 元。缺尾保持预留。调用次数上限、计量、报价、供应商账单和真实可用余额应分开解释。服务商没有提供这里所需的硬金额或 Terra 生成令牌闸门。
- 普通回复 Terra high，接收 2048，连续无进展 63 秒。长自主配置 max，Terra 接收最多 15000，Flash 默认 4096，只有显式扩展的授权允许 15000。长自主请求允许连续 300 秒无进展。有效内容或新用量可以延长空闲计时，重复心跳不能延长时段。平台、中间代理和硬截止仍可能更早结束请求。此处的 max 为请求档位，不能对所有供应商证明实际算力。
- 对有完整终态和用量的自主超限，`native.terminal_limit` 关闭本轮，保留计费及已有进展，不执行残片。对于可订正的工具提案，下一次有许可的计算可见具体拒绝。真实沙箱在未发布文件、无外部效果、回执匹配的受限情形下返回 125，允许模型换一种合规方法。对缺尾、身份不符或可能已生效的工具必须停止核查。不能自动把这些失败转成成功。
- [period_review.py](../sandbox/period_review.py) 仅复核特定旧版故障。独立重放与控制端交叉验证原签名、失败类型、动作和账本。直接复开仍拒绝。一般中断只能在证据满足时使用 `--verify-closed` 检查、`--seal-closed` 封存已验证副本或 `--reconcile` 完成已 drain 的归档。后三者中写入操作需操作者明确授权。没有自动重试或启动。
- 每个受管记录段封存一次，期间有追加日志。默认私有身份 48 份，每份 8192 项、64 MiB。`--extend-archive` 仅在具体身份获准后扩至 96 份。`--extend-image` 另行授权扩至每份 65536 项、256 MiB。两者都不删除旧数据、不新增模型授权。配额独立于文件系统剩余量。记录快速增长时仍可能提前耗尽。
- [本人观测站](../monitor/README.md) 通过只读投影显示调用、已核验的交付和工具状态。即时进度可能早于轨迹封存。私有字段显示另需设备和材料授权。诊断、实验报告及其他后端不接收这份显示副本。

## 同一轮内的动作和结果

启用双后端时，已执行且回执可核验的 Bash 工具调用会写入原生 `reasoning.cmd`，随后记录 `shell-output`。字段中保存的是可执行指令。供应商私有推理、未执行的批次后缀和被拒绝的提案不会经此入口写成历史动作。只有关联的成功任务可以用 `FINAL` 结束，标准输出中的同名文本没有控制权。原生上下文保留最新结果和同批命令，极长字段使用带原始步骤引用的节选。`current_wake` 给出当前这次 Monolith 唤醒已记录的操作数、最近至多六项状态、退出码和副作用回执计数。模型可按需要继续、转向或休息。这些标识和记录不能充当新的工具授权。
