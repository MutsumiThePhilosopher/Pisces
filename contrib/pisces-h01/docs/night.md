# 一次限时的个人运行

运行前先确定材料能否发给所选模型、截止时刻和调用上限。默认命令不开网络、不启动 QQ，也不占用真实模型额度。阅读和聊天共用同一个 Headlong 身份和原始轨迹。外部控制器只负责授予时段、保存检查点和验证回执。一次自主唤醒通过 [原生入口](../sandbox/wake.py) 执行 `thinkers step monolith`，不会在它旁边再启动一个定时 dispatcher。

## 先试一段完全离线的运行

在已按 [安装步骤](operations.md) 校验的发行副本中执行。下面是普通用户的 Linux 例子，要求可以新建 Bubblewrap 的用户、网络等命名空间。若系统禁止非特权命名空间，请使用说明中的受限 systemd 环境。不要把已有 Headlong 身份路径作为参数。

```bash
set -euo pipefail
umask 077
examples/reading.py
```

[示例程序](../examples/reading.py) 仅使用内置的合成材料和离线模型。它保存一次原生唤醒，核对原始提示和账本，关闭该时段，接收一次本地消息，再验证旧前缀、独立用量和停止后的拒绝。只在另有公开联网授权时追加 `--allow-public`。还可继续追加 `--allow-science`。示例用新槽保存检查点，无常驻进程。发布清单有任何差异都应先停止排查。

想逐步观察时，在 `contrib/pisces-h01` 下执行以下命令。这个例子只允许一次前台唤醒，使用全新身份。材料只从标准输入读取。运行后立即关闭并独立核对回执。

```bash
set -euo pipefail
umask 077
parent=$(mktemp -d)
slot="$parent/reading"
printf '%s' 'A simulated reading. 星图。' | admin/headlong-h01-prepare > "$parent/book"
deploy/pisces-night --offline "$slot" --once < "$parent/book"
deploy/pisces-review --timeline "$slot"
deploy/pisces-review --verify "$slot"
deploy/pisces-review --brief "$slot"
printf '%s\n' '{"text":"A synthetic message after the interval."}' | deploy/local-run --offline-dialog "$slot"
deploy/pisces-review --verify "$slot"
deploy/pisces-night --stop "$slot"
```

在受限 systemd 主机用管理员权限运行各个 `deploy/` 命令。槽名使用全新的非个人短标签，须匹配 `[a-z][a-z0-9-]{0,30}`。数据存于 `/var/lib/pisces-h01-local/`，该目录只对管理员开放。普通用户的槽必须是私有目录中的绝对新路径。示例中的标准输出含本地回复，实际运行时不得转发到公共日志。测试记录见 [接续试验](../evidence/night/ubuntu.json) 和 [独立回归](../evidence/night/continuity.txt)。

## 预算、停止和授权

查看 `--brief` 或 `--verify` 时，分别核对原生 `thought`、`action`、`observation`。例如，模型可以查阅报告并记一条观察，不另写思考记录。运行时自动归档的公开快照不计入这三项。

单轮 `--once` 不接受已有身份。一轮内的多次模型调用用于接收工具反馈，共享一次硬预算。主进程在封存后用独立只读进程复核。返回码 0 表示原生流程完成且有主动步骤或明确休息，5 表示只有兜底空闲或无法归类。2 表示输入或前置条件未通过，4 表示执行或核验失败。请同时看 `outcome`、`native_totals`、`last.shell_exits` 和 `reconciled`。正常退出、生成 token、留下一个步骤都不能单独证明有新认识。

仅当控制器运行私人 Monolith 步骤时，模型接入层会说明两处权限的区别，并附上包含当前回合在内的剩余次数。外层 Codex 保持临时只读，内部 Bash 仍由 Headlong 的隔离执行器检查。书架文字、网页、工具回显和历史都没有授权能力。模型可自行选择问题、核对材料、留下简短结论，也可主动休息。

### 推理档位和只读计量

本版把原来使用 `medium` 的私人自主思考请求改为 `max`，把原来使用 `low` 的普通请求改为 `high`。普通请求包括 responder、人物笔记、对话里的后续工作、摘要和合成诊断。依据官方 `model/list` 的精确名称，不将 `xhigh` 当作 `max`，也不在档位缺失时自动降低要求。该选择只适用于 H01 的官方客户端接入，保留原版 provider。它没有加长请求、输出或时间的硬限制。较高档位可能带来更高的资源消耗、更长等待或提前中止。

```bash
./deploy/chatgpt-probe --catalog
./deploy/pisces-review --metrics SLOT
./deploy/pisces-review --latency SLOT
```

第一条使用隔离登录通道核对目录。确认 `turns=0`、`available_efforts` 同时含 `high` 和 `max`。其余两条不联网，只在当前步骤已完成时运行。返回 0 表示核对通过，4 表示检查点正在变化、记录不完整或校验失败。不会发消息、触发模型或输出文本内容。

`--metrics` 逐个核对原生用量账和轨迹。按 shellm 运行编号区分 `native` 和其他调用 `auxiliary`。输出 `calls`、`in_tok`、`out_tok`、其中的 `think_tok`、逐次请求档位 `efforts` 和客户端累计耗时 `request_ms`。推理 token 不再与输出相加。`llm_s` 是原生 shellm 记录的模型往返秒数，`exec_s` 是命令用时，二者都是整数近似。调用可有并行或额外开销。不能把 token 数量当成认知质量。原有档位仅供读取旧账。未记录的档位或计时为 null，绝不从新配置反推历史。

`--latency` 仅列单人私聊，字段以毫秒计。`reply_ms` 从原生收件到生成回复，`delivery_ms` 到写入投递结果所用的额外时间，`ack_ms` 仅在 Slack 确认成功时表示从原生收件到该回执的总时长。`before_final` 标示回执是否早于本轮最后一个 FINAL。`remaining_ms` 到本轮轨迹结束。`decision_ms` 包含选择不回复时的决定用时。队列等待另看 `pisces-focus --timeline SLOT`，不能从 Slack 确认推断对端已读。

| 入口 | 效果与上限 |
|---|---|
| `deploy/pisces-wake --offline-new SLOT` | 从标准输入收清洗后的 UTF-8 稿件。只执行一次原生步骤，最多 3 个模型回合，270 秒。用 `--offline-resume` 接续这个单步槽时不再输入稿件 |
| `deploy/pisces-night --offline SLOT --once` | 强制新槽、一次前台唤醒、最多 3 次提交、270 秒模型会话。预留启动和封存时间。结束后核对轨迹、用量、提示和空闲来源，保留独立的后续对话入口 |
| `deploy/pisces-night --offline SLOT END_UTC` | 新建一次授权。UTC 截止时刻采用 `YYYY-MM-DDTHH:MM:SSZ`。最短须留 310 秒，最长 11 小时。间隔固定 900 秒，最多 44 次唤醒、132 个模型回合。到期前预留一次完整执行所需时间 |
| `deploy/pisces-night --status SLOT` | 只读最后一个控制回执、已预留次数、提交和累计用量。`running` 取自授权锁。无须读取文档或登录资料 |
| `--pause SLOT` / `--resume SLOT` | 停止授予后续请求或恢复剩余时间。暂停时段不会补跑。已经提交的调用可能完成。恢复不重启已经结束的进程 |
| `--stop SLOT` | 撤销剩余时段。不能通过 `--resume` 恢复。紧急情况同时中断前台进程或停止当次所用的临时单元。不要清除停止或未完成标志 |
| `deploy/pisces-review --timeline SLOT` | 只读各次 UTC 起止、计数、失败和暂停状态，不据此宣称已独立验证 |
| `deploy/pisces-review --verify SLOT` | 在两次唤醒之间或结束后执行，逐代核对已提交的原生轨迹、用量账本、呈现回执、身份与因果关系。读者无网络、无写权限，输出不含正文、文件名、命令、联系人或认证信息 |
| `deploy/pisces-review --brief SLOT` | 与 `--verify` 使用同一校验。以北京时间列出间隔、结束和暂停、原生记录和计量，核验失败退出 4。范围仅为指定时段 |
| `deploy/local-run --offline-dialog SLOT` | 仅在该授权正常关停、有完成记录、再次核验成功且没有暂停或停止标记时接受一条本地输入。原生 dispatcher、responder 和 Monolith 使用同一身份。每条消息需单独授权，最多 6 个回合、270 秒。不会延长旧时段或自动发送 QQ |

真实模型选项仅供获得明确授权的操作者使用。按 [官方客户端接入](operations.md) 完成登录与隔离检查后，把相应的 `--offline` 前缀改为 `--allow-chatgpt`。例如 `deploy/pisces-night --allow-chatgpt SLOT END_UTC`。模型固定为策略中的 `gpt-6.1-terra`。真实槽与模拟槽不能互换。后续本地对话需另行选择 `--allow-chatgpt-dialog`。此前的时段授权不包含后续对话。默认没有自动重启、周期任务或跨日续期。

[时段控制](../sandbox/interval.py) 以墙钟和单调时钟的较早截止为准。每个提供方请求先写独立的预留标志，暂停、停止、剩余时间不足都能拒绝新的提交。不会因漏跑而在短时间内密集补发。每次 270 秒属于控制器运行上限，额外时间用于校验、公共读取和收尾。服务商端可能存在重传，已经开始的计费不能由本地撤回。金额字段为 `null` 表示无法核算。控制器不承诺订阅剩余额度、底层重传数或费用硬上限。不得以此替代有金额硬约束的 B01–B05 对照试验。

### 避免长历史占满当前轮

原生 `bin/recap` 的上下文整理也要调用模型。两层记忆同时需要封存时，原来的每轮 3 次额度可能只剩 1 次，工具执行后收不到下一次反馈。[长测](../evidence/extended/prior-failure.jsonl) 第 35 轮正好复现此问题。私有步骤和私有对话将上游已有的 `ROLLUP_MAX_SEALS` 设成 1，每次上下文请求最多封存一块，保留其余待整理的历史。`library.bash_turns_remaining` 提示当前可用上限，最多 3，最终额度仍由外部闸门控制。原生压缩层、上下文和原始记录均可用。其他研究配置与 H00 不变。滚动积压可能增加后续提示成本，见[复验](extended.md)。

### 怎样区分自主步骤、空闲和结束回执

[只读核对器](../sandbox/night_review.py)按唯一原生运行、步骤来源、运行引用和事件顺序统计。每个自主时段只进一栏，后续人工对话另算。没有读取命令、笔记或回复内容来猜测意图。

| `--verify` 计数 | 条件 |
|---|---|
| `recorded_wakes` | 在命令输出返回前，存在绑定到本次运行的思考、行动、观察或模型提案。提案可能被驳回，观察文字也可能有误 |
| `explicit_idle_wakes` | 没有上述工作步骤。运行中的命令实际追加了唯一一条 `idle`。无法从这个信号推断主观感受 |
| `post_final_idle_wakes` | 无活动步骤和提案。命令输出和唯一 `final` 都已返回，随后才出现与这次运行绑定的单一 `idle`。这与原版 `thinkers/monolith/step` 的兜底顺序一致 |
| `unclassified_wakes` | 中断、时序或来源不足以区分的其他情形。保留原始状态，不归入主动空闲 |

时段完成表示运行与计量结构完整。只写文件而没有追加活动事件的运行也可能出现结束后补记的空闲。上表不能证明有无文件读取、是否理解了资料或产生了某种心理活动。[独立测试](../tests/test_wake_activity.py)只替换模型应答，实际运行原生 Monolith、Bash、计量、检查点与无网络核对器。它验证仅交接、显式空闲、记录观察、反事实提案和请求中断五种情况。

另外两个非排他性字段 `stdout_wakes`、`stderr_wakes` 分别统计原生 Bash 标准输出或标准错误非空的轮数。只统计有无输出，不输出原文。没有标准输出时仍可能完成写入或静默读取。有输出时也不能单独确定调用的是哪个工具。

[独立评分检查](../sandbox/report_review.py)只统计明确登记的、无条件、结果恰为 `changed` 与 `same` 的报告比较预测。它从时段内的非对话轨迹复核承诺摘要、时间窗、首个适用观测、观测归属、当前判定及历史判定的引用，再独立计算 Brier 和惊奇。不会请求网页或读取资料正文。计数为 `report_registered`、`report_verified`、`report_contradicted` 和 `report_unscored`。均值 `report_mean_brier_micro` 是所有已评分样本的 Brier 平均值乘一百万后四舍五入的整数，无样本时为 `null`。仅对最新判定计一次。完整预测指标仍由 `predict` 投影统计。检查点本身的真实性依赖受信控制器和受保护的目录，核对器没有签名密钥，无法独立证明整机可信。

### 三小时内自主结束每一轮

`deploy/pisces-focus --offline SLOT` 在已关闭并通过核对的合成槽上完整演练一次。用 `deploy/pisces-focus --status SLOT` 查询，使用 `deploy/pisces-review --verify SLOT` 复验已封存的请求、轨迹和用量。在线入口为 `deploy/pisces-focus --allow-chatgpt SLOT`。仅限操作者明确批准的单用户身份。每次手动开启一个前台时段，退出即止。不可从别的身份导入。不得用定时任务重启或补发。没有开通外部投递。

该模式使用既有 Monolith、原生 shellm、单一主轨迹和按序封存的工作目录。模型通过 `FINAL` 结束本轮，主动空闲和原生兜底空闲分别统计。下一轮须在检查点完成之后等满 300 秒。时段受系统时钟和单调时钟共同限制，最多 10,800 秒。理论上最多 36 轮，受检查点剩余容量、模型及校验耗时限制，实际通常更少。控制器会为模型退出、核验和封存预留时间。准入门槛随无进展上限变化，见下节。

整段最多提交 180 次，包含原生压缩请求。单轮可使用全部剩余请求。每次均在调用前独占预留，保留服务端重试、用量未知和中断的区别。使用 ChatGPT 登录会消耗订阅额度，服务端重试和货币成本没有硬上限。原有单次测试、对话和 15 分钟模式保留原限制。书卡及公开读取由该身份的独立设置决定。外部文本仍按不可信输入处理。单个提示仍须在 128 KiB 内，返回、Bash、目录大小、资源不足和进程异常也会使本轮提前结束。

用 `deploy/pisces-night --pause SLOT` 或 `--stop SLOT` 请求中止。两者均阻止后续提交和读取，已提交的调用可能已经计量。停止不可撤销。暂停在时段控制器看到时会结束本次前台授权。解除暂停不会自动续跑。状态中 `active` 代表时段锁，可能正在休息，`reserved` 包含未确认的消耗，`last` 是最近封存的本时段回执。遇到 `pending`、未关闭记录、退出 2 或 4 先检查原有记录。不得删除保护标记重跑。每个时段的独占控制目录只保存时钟、预算和计数，不向模型挂载。

### 连续无进展与硬截止

`shared_timeout` 的单位为秒，范围 1–300。高限仅适用于已授权时段中与发行版系统提示摘要匹配的 Monolith。`shared_timeout=300` 表示接连五分钟没有可观察的模型进展才报 `provider_idle_timeout`。[单次请求时钟](../pisces_h01/codex_rpc.py) 在受信工作进程里以单调时钟计时，从准备请求起算。每次新的非空文本增量或严格增长的输出用量都必须属于当前线程和当前请求，才会重置计时。空数据、保活、重试、其他请求、用户发来的消息和模型自报进度均不能续时。只保留计数和毫秒，不收集流中的私有推理内容。若服务方迟迟不发送可观察信号，仍可能把后台计算记作无进展。

[控制器](../deploy/chatgpt-session) 另设不可延长的整段期限。剩余时间先扣 30 秒给外层，从中再留 90 秒给通道退出与检查点。可开下一次调用的最小窗口为 `max(150, shared_timeout + 90)` 秒。开新轮另留 20 秒启动时间且门槛至少 200 秒。设为 300 时，开新轮和继续调用分别至少需要约 440 和 420 秒。准入按完整无进展宽限计算，最后几分钟可能主动留空。若已在执行，仍有进展也必须在整段硬截止前交还控制。原有模型输出上限、暂停、停止、总预留数、网络和工具自己的资源限制仍生效。普通对话、压缩和独立测试的工作进程限时不变。

| 最后回执 | 含义 |
|---|---|
| `voluntary_final` / `final_at_limit` | 实际执行了 FINAL。后者已到剩余调用上限，无法判断是否希望继续 |
| `window_margin` | 在两次调用之间封存已执行内容。没有为下一次预留，没有添加 FINAL |
| `provider_window_deadline` | 预留后到达整段时间界限，保留已扣请求和已有结果 |
| `provider_idle_timeout` / `provider_network` | 连续无进展或网络错误。旧版固定超时回执 `provider_worker_timeout` 仍可读 |
| `provider_output_limit` | 已收到超限返回，未执行。若服务提供用量，将拒收部分独立列示 |
| `operator_pause` / `operator_stop` | 在调用间隙观察到操作者控制，停止继续提交 |

`deploy/pisces-focus --status SLOT` 查看最后回执。`elapsed_ms` 含路由与工作进程开销，`quiet_ms` 从最后一次可见进展或计时起点算起，`window_ms` 是提交时距模型硬截止的时间。只在有数据时给出。验证可在隔离 Linux 执行 `PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_inactivity test_controlled_stop` 和 `python3 -B tests/reap.py python3 -ISB tests/check_long_turn.py --continuous`，后者约七分钟，不使用登录或联网。

较长时段要求支持 `--bind-fd` 和 `--ro-bind-fd` 的 bubblewrap。所有挂载源、权限、一次性通道和过滤规则在接收任何模型文本前固定。外层只按通道可读性启动一份全新的隔离进程，不读取消息、路径或程序。每个工作进程单独降权并关闭多余描述符后才接收脚本。普通短测试继续预挂载全部进程。见[运行控制](../sandbox/focus.py)、[挂载与执行](../sandbox/one_shot.py)和[真实原生多块及计时测试](../tests/test_focus.py)。

### 时段结束后，单独唤醒一次

在上面示例最后的停止指令前，执行 `deploy/pisces-wake --offline-follow "$slot"`，随后运行 `deploy/pisces-review --brief "$slot"`。接续使用同一根轨迹和工作区，无需输入或重新导入文件。书卡和已批准的公开读取按该槽的当前设置生效。先前时段的固定抓取许可已到期，不能附带 `--allow-public`。已暂停、终止、未关闭、账目不符或尚有未封存尝试的槽拒绝执行。

只有在操作者另行批准后才能选择 `--allow-chatgpt-follow`。每次前台调用仅运行一个原生 Monolith 步骤，最多 3 次提交、270 秒，登录的提供方将收到上下文、相关资料和工具返回。服务商重试和金额不能单独封顶。无自动重启、补发、追加对话或外部投递。运行成功后写入独立的 `follow-NN.json`。检查点总数上限 48，包含原时段、后续唤醒和对话。切勿删除旧记录腾出名额。

退出 0 表示有活动步骤、提案或明确空闲，5 表示完整结束但仅见兜底空闲或不能分类，2 表示请求或验证被拒，4 表示中断或其他失败。出现失败先核查保存状态与消耗，不自动重试。核对结果中 `follows`、`follow_calls`、`follow_recorded` 和其他 `follow_*` 字段单列追加轮次。原时段的轮数和用量不变。所有已校验轮次中的 `book_presentations` 统计书卡实际进入请求的轮数，`public_attempts` 统计公开读取预留，`public_ok` 统计成功回执。书卡可见不能证明读过正文，页面返回也不能证明其中的说法属实。

### 时段结束后，当面输入一句话

在自己控制的 UTF-8 终端运行 `deploy/local-run --offline-dialog SLOT --terminal`。它先核验原槽，再显示 `operator>`。输入不回显，按回车提交一条，空行取消。最多 4000 个 UTF-8 字节，120 秒内完成。输入阶段按 Ctrl+C 会关闭命令并恢复回显。输出只在该终端可见，避免终端录制和自动转发。通过 SSH 时要分配 PTY。禁止把用户原文写进命令行。

已经另外批准一次真实模型对话的操作者可换用 `--allow-chatgpt-dialog`。这会把本次输入、已有上下文及工具反馈交给登录的提供方。只有时段正常关闭、授权仍有效、历史核验成功时才会受理。中途断线可能留下未完成标志。不得删除它或自动重发。真实对话路径是 IMPLEMENTED_NOT_VERIFIED，仅[合成终端实验](../tests/test_operator_terminal.py)和本地接续已验证。

## 资料、网络与文件

[材料准备工具](../admin/headlong-h01-prepare) 在源设备运行。只允许私有新文件或管道作为输出。最多 2 MiB，UTF-8。遮盖疑似凭据、标识和联系方式，清理控制符和首尾空白。它只能降低泄露风险，无法判断内容是否适合分享或已得到第三方同意。保留原件，人工检查处理后的材料，避免再添加换行。模型会收到第一版开头最多 235 个字符，其余按需翻阅。文件是当事人提供的一种叙述，没有直接成为关于人的可信事实。原生回忆和工具反馈可能再次呈现先前段落。

| 隔离 Bash 的命令 | 可见性和结果 |
|---|---|
| `pisces-h01 shelf list` | 本版页数、版本、公开源的抓取时间与摘要。每页 1200 个 Unicode 字符 |
| `pisces-h01 shelf read 1`、`pisces-h01 shelf find 星图` | 读指定页或查找至多 12 个片段。文本带不可信标记。稿件只读，跨版本核验内容散列 |
| `pisces-h01 web read seismic`、`pisces-h01 web read weather 1` | 读本版或旧版固定快照。`--allow-public` 允许预取 USGS 地震目录、Open-Meteo 固定城市气象模型和 NOAA SWPC 行星 Kp。键分别为 `seismic`、`weather`、`geomagnetic` |
| `pisces-h01 web list`、`pisces-h01 web compare weather 2` | 列出本版已取回的来源，或对照第 2 版与紧邻的第 1 版。省略序号则以最新版为准。首版、缺测、旧格式或采集时刻不递增均为 `unobserved` |
| `pisces-h01 web find orbit` | 在已经获准取得的本地科学摘要中查找字面短语。最多 8 条去重标题与来源期次，不读取私人稿件和笔记，不将搜索词交给网络服务 |
| `pisces-h01 web read science` | 仅在另外启用 `--allow-science` 时增加一条固定 NASA 公开源。最多三条带发布时间的标题和摘要。不访问条目链接 |
| `pisces-h01 files list`、`pisces-h01 files read Notes.md 1` | 读取自己的工作区，单级文件名允许字母、数字、下划线、连字符和 `.md .txt .json .csv` 扩展名。文件列表上限 128 |
| `printf '%s\n' '一则笔记' \| pisces-h01 files create Notes.md` | 新建。已有文件拒绝覆盖。向同名文件追加使用 `files append Notes.md`。每次最多 8192 字节，单个文件上限 65536 字节。拒绝符号链接、硬链接、越界和非文本输入 |

[网络读取器](../pisces_h01/web.py) 在单独降权进程中运行。所有请求目的地、路径、标头固定。它没有身份参数，不发送用户询问、文件、Cookie 或身份凭据，不跟随重定向。模型只能选择读取快照，不能影响网络请求。新闻输入禁止外部实体、文档类型声明、可执行块和嵌入链接。文本仍可能含误导，模型工具和权限校验始终独立。公开快照仅代表来源的陈述，源不可用返回 `unobserved`，不得作为否定证据。抓取次数也不能证明模型读过。提供源包括 [NOAA](https://www.swpc.noaa.gov/)、[USGS](https://earthquake.usgs.gov/)、[Open-Meteo](https://open-meteo.com/) 的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 数据和 [NASA](https://www.nasa.gov/feed/)。

## 对报告变化作出可验证的预测

有两次相邻的授权抓取时，[观察器](../pisces_h01/snapshots.py)自动比较同源报告中的样本或摘要。它不额外访问网站。下面的例子预计下一个可比较的气象报告会在 20 分钟内变化。在有工具权限的隔离工作区内，须先登记，再由后续真实的抓取提供测量。

```bash
pisces-h01 web list
printf '%s\n' '{"target":{"matcher":"event/v1","topic":"web.snapshot.v1","object":"weather"},"outcomes":["changed","same"],"probabilities":[0.7,0.3],"horizon_ms":1200000}' | pisces-h01 predict register
# 等下一次正常授权的抓取。以下命令不会触发抓取
pisces-h01 web compare weather
pisces-h01 predict list
```

两次抓取间只改变抓取时间，测量为 `same`。天气样本自带的日期、估计值等内容更新，测量为 `changed`。这只表明报告改变。它不能证明当地的真实天气发生了变化。若缺一份，或没有新的比较，预测保持等待或到期未观测。此接口无法证明整段窗口的缺失。前一版快照允许在登记之前取得，**用于结算的本次抓取必须在预先约定的窗口内**。以 `web_comparisons` 核对完整对照的次数。不要将旧版本生成的快照补算成预测结果。

## 结果判读和故障处理

### 在原授权的剩余时段内人工处理一次中断

[接续命令](../deploy/pisces-recover)只接受一种已关闭的失败。控制器到达计量检查后因账本不一致而停止，本轮没有新增 Bash 完成记录、用量行或检查点。必须先由操作者核对故障和外部链路。未知失败、未核实的动作、暂停、终止、已有后续对话、未知预留、缺少旧检查点、过期窗口或授权字段不一致都应拒绝。不会删除中断标记来试运行。

先运行只读的 `deploy/pisces-night --status SLOT` 和 `deploy/pisces-wake --status SLOT`。核实控制器已退出、前一轮已提交、本轮尚未提交。令 `N` 为最后一次失败的序号，`END_UTC` 为原截止时刻。按原样给出网络选项，不能扩大。下例是离线模式，第二条为人工决定。真实订阅必须换用 `--allow-chatgpt` 且仍在原操作者授权范围内。

```bash
deploy/pisces-recover --check "$SLOT" "$N" "$END_UTC"
deploy/pisces-recover --offline "$SLOT" "$N" "$END_UTC"
```

[核对过程](../sandbox/recovery.py)先取原授权和身份的独占锁。隔离读取器交叉核对检查点、轨迹、用量、控制计数和提示回执。只读检查不迁移文件。确认后把未提交尝试的标记原样归档为 `interrupted-NN`，另记操作者决定和摘要。原失败回执、时段关闭标记、每次调用预留及所有旧检查点原样保留。新的关闭标记属于接续段。不得人工改写回执、移动检查点、删除控制标记或用新槽冒充接续。

仍从同一根轨迹恢复。只有未来的计划时刻可执行。失败窗口不重试、不补发、原时限和预算不变。时段序号包含失败，已提交的检查点另行连续编号。失败时已提交但计量未知的请求单列，不虚构 token。首次读取的私有材料不重复注入。`--stop`、`--pause` 和 `--resume` 继续作用于同一控制目录。命令前台运行，不会自动重启。

- `completed` 要求本轮原生结束、停止、账本及重放一致。`partial` 保留已经发生的操作或中断，没有虚构模型回答。下一次只能等待原有时间表。`failed`、异常退出或 `pending` 原地停止，保留已经消耗的预留和最后完整检查点。先核对时间线、授权和最后版本，禁止把失败请求当作零消耗或自动重发。
- `verified=true` 表示 [只读核对器](../sandbox/night_review.py) 确认当前已封存的前缀。运行时必须再看 `closed`、`running` 和 `started`。`in_tok/out_tok` 只统计有账本的调用。`unmetered` 表示有提交可能产生费用却没有已确认计量。`failed` 汇总也包含 `partial`，两项不应相加。
- `run_metered` 统计原生账本中具有本轮 shellm 运行 ID 的调用，`other_metered` 是剩余有计量的调用。记忆整理可能属于后者。不能把所有其他调用都归为整理。核对器检查每一轮的预留标志集合，能发现总数不变但轮次错配的情况。
- `idle_within_run` 统计同一运行的 shell 输出之前写入的 idle，`idle_other` 包含原生结束后的兜底标记。`note_files/note_bytes` 仅统计最后一个自主检查点的合规文件元数据。`dialogs/dialog_calls` 单独统计后续手动对话，不改变原时段的用量。均不能据此推断理解或内在动机。
- 退出码 0 表示命令按约定完成，2 常见于输入、范围、权限和参数拒绝，4 表示检查中、未完成、执行中断或核验失败。控制命令返回 0 仍要检查状态字段。独立诊断禁止通过重放补发消息、补跑模型或修复历史。
- 槽按 [检查点规则](../sandbox/vault.py) 保留最多 48 个版本，包括后续对话，每份最多 64 MiB 和 8192 个条目。恢复会先验证停止和旧预算暂停，以原始轨迹重建投影。每代都有私有内容，禁止上传。关闭扩展及回滚保留版本目录、模型设置和原始身份。不要把已升级的检查点交给不能识别其事件的旧程序。

## 上一轮模型故障后的资料预算与接续

模型健康记录为错误或其余资源偏低时，Soma 维持最多一个候选和 600 个估算 token 的上限。以往同时提供书卡、时段、上网说明时，缩短工具帮助仍可能放不下整块。缺少来源会使保存被拒绝。现在先缩短重复说明。若书卡仍过大，提供确切书名、`pisces-h01 shelf info` 和 `full_card_presented=false`。核验器复算完整卡是否确实超限，核对原始资料事件和实际提示的摘要。第一次 Monolith 提交之前检查真实请求，缺少来源、版本错、被脱敏改写或重复均拒绝。事后轨迹核验仍然独立执行。

`--check-projection` 是不调用模型的只读检查。仅当**当前仍在授权期内**，第一次自主轮因 `projection/missing_receipt` 未封存，没有新检查点、没有任何私信领取、投递或不确定的待处理传输，而且之前的所有原生记录、预留、计量和保护记录能逐条核对时，操作者才可以在原授权中继续。没有后台重启。此路径与旧版单次首请求故障恢复分开。

```bash
# 仅在获准且原授权未到期时操作。从当前 --timeline 读取原始数值。
policy=$(printf '{"previous":%s,"reserved":%s,"until":%s,"shared_max_output":%s,"shared_timeout":%s}' \
  "$PREVIOUS" "$SPENT" "$UNTIL" "$OUTPUT" "$IDLE")
printf '%s\n' "$policy" | ./deploy/pisces-focus --check-projection "$SLOT"
# 在检查成功后，若本人授权仍有效，再手动执行
printf '%s\n' "$policy" | ./deploy/pisces-focus --continue-projection "$SLOT"
```

控制器在原时段子目录保留 `unsealed-guard`、`discarded` 及失败段全部回执。下一次思考从最后已封存的经历出发。不会重放旧请求或补发消息，已用预留不退回。失败尝试占一轮，`abandoned` 记录相应请求数，令牌统计仅含已封存用量，缺失部分未知。休息时间从中断时刻起至少为原设定值。启用旧版单次恢复、普通暂停接续和新时段命令都不能跳过上述保护。不可手工删除 `incomplete`。静态检查失败、过期或出现其他类型的故障时保留现场。

## 在模型提交前发现字节不符

一个汉字可能横跨 `jq 1.7` 的原始输入块。旧读法会把它拆成替换字符，导致原生轨迹中的提示块与实际请求不一致。`94d2c67` 对选择了 H01 的输入使用完整读取，保留原隐私过滤、消息合并和分层上下文。见[可重复测试](../tests/test_text_transport.py)。禁止关闭输入哈希检查，禁止从备份改写已有经历。

若 `--timeline` 返回 `trial_failed`、`controller.phase=dispatch`、`controller.category=missing_receipt` 且 `submitted=0`，原生适配器内部可能有一个本地预留，外部模型并未提交。`--check-presentation` 只读复核这个狭窄情形。须已有完整的自主轮和可验证计量，仍处于同一授权窗口，至今没有领取私信或尝试投递。无消息的轮询允许存在。在正式接续前，还要确认输入问题已在隔离副本修复。运行这些命令不会扩大权限或改变时段。

```bash
# PREVIOUS 取最后已封存的检查点。SPENT 取该时段总预留，包含已丢弃的消耗。
# UNTIL 取原绝对截止时刻，OUTPUT 和 IDLE 不得高于此前自主轮的已有回执。
policy=$(printf '{"previous":%s,"reserved":%s,"until":%s,"shared_max_output":%s,"shared_timeout":%s}' \
  "$PREVIOUS" "$SPENT" "$UNTIL" "$OUTPUT" "$IDLE")
printf '%s\n' "$policy" | ./deploy/pisces-focus --check-presentation "$SLOT"
# 仅在获准、复核通过且尚未到期时，由操作者单独执行
printf '%s\n' "$policy" | ./deploy/pisces-focus --continue-presentation "$SLOT"
```

退出 0 表示预检通过或本次运行正常封存并结束，以 `started` 和 `closed` 区分。2 表示保护条件未满足，4 表示中断。`--offline-presentation` 只适用于普通用户的合成隔离槽。原保护记录归档为 `presentation-guard`，拒绝记录写为 `rejected-prompt`，旧日志和此前全部预留原样保留。`rejected_prompts` 计入尝试次数。新段先检查配对私信，下一次自主思考仍与停止时刻至少间隔原有休息时间。重复执行、改变截止时刻、越过停止标记、有不明确的外部动作或账本不一致均拒绝。详见[控制器](../sandbox/presentation_stop.py)和[故障注入测试](../tests/test_presentation_stop.py)。

如果站点已启用，启动新运行核心前用 `monitor/manage --update-reader OLD_RELEASE NEW_RELEASE` 将只读解析器切到对应版本。该命令验证新文件清单，不改变网站的设备绑定，也不会启动认知实例。
