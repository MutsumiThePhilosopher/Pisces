# H01 自主认知的实际入口

**机制状态为 IMPLEMENTED_AND_TESTED。** 本次让同一段原生思考可以自然切换读、想、回忆、验证和休息。是否更常出现持久的兴趣与跨经历联系仍为 PARTIAL。见[五组真实模型对照](cognition-study.md)。旧版参数与慢请求验证固定在 `2d3f3acace576215108ded0893cb7a8a576ef007`。当前运行核心为 `94d2c670024983debfaa21b6bff3812d1bf9accb`，加入 UTF-8 传输修正与未提交输入的手动接续。观测站单独部署，绑定同一原生身份。

## 一次唤醒究竟加载了什么

在 Headlong 中，已经建立的身份有自己的 thinker 副本。直接修改仓库中的 prompt.md 既不能保证老身份收到它，也会改变关闭扩展时的对照。这里按实际装配顺序核对。

| 位置 | 旧约束和修订 | 如何查证 |
|---|---|---|
| [身份加载](../sandbox/profile.py) | 以前直接运行身份中的旧副本。现在只给可识别的原版模板及兼容步骤做临时覆盖。订阅、个人身份、工作区和长期记忆沿用原内容。遇到不认识的自定义模板拒绝替换 | [开关、版本、原始副本](../tests/test_cognition.py) |
| [原生 step](../../../thinkers/monolith/step) 与 [生效模板](../thinkers/monolith/prompt.md) | 过去开头、末尾、连续 thought 提示和目标提醒共同强化每次只能选一种功能。现在保留 act、think、learn、recall、goals、values、share、idle，允许互相引出、改变方向或不继续。去掉由定时信号催促发送或按时关心某人的表述 | 请求全文中查 `Following an interest`、`Related memories`、`Keeping continuity`。旧版 [prompt.md](../../../thinkers/monolith/prompt.md) 仍供关闭扩展时使用 |
| [原生 shellm](../../../bin/shellm) 与 [隔离系统提示](../thinkers/monolith/shellm.md) | H01 用完整的专用系统指令，替换原先关于通用任务、宿主安装、后台运行和简短交接的文字。一个响应受单个 Bash 围栏协议约束。块内可组合命令，块间能利用真实反馈 | [原生模型请求示例](../evidence/cognition/unicode/window-example.json)。Docker broker 和上游 Bash 解析协议保留 |
| [脱敏](../../../thinkers/_lib/common.sh) 与 [上下文](../../../bin/context) | 私有运行在装配前从标准输入完整接收 UTF-8，保留原有隐私过滤和角色处理。发送前比对模型输入中候选块的完整字节，存档时独立重核 | [四种字符对齐测试](../tests/test_text_transport.py) |
| [适配器](../pisces_h01/codex_rpc.py) | 将简短发现、单一想法、简短结论等通用指令拆开。私有自主轮可在轨迹或私有文件中保留解释、反驳、想象、未解问题和自传式联想。没有要求交出私有推理。`render` 生成实际的 `thread/start.baseInstructions` 和 `turn/start.input` | [原始请求和接收记录](../evidence/cognition/paired)。输出仍是受约束的 JSON 字符串，外层 Codex 会话为只读、临时、禁工具、禁网络 |
| [attention](../pisces_h01/attention.py) 与 [书架和时段](../pisces_h01/library.py) | 候选和材料可激发思考，也可略过。区分缺证、假想、观察与认识。共享预算提供上界，允许没有即时用途的活动。书架来源和目录指针受核验，正文按不可信输入处理。旧的简介只用于识别老回执 | [旧新说明摘要](../tests/test_cognition.py)、[低资源测试](../tests/test_low_context.py) |
| [调度和回复](../sandbox/inline.py) | 本人的即时聊天仍由原生 responder 处理。轮中消息和处理状态在下一次调用前作为有来源的反馈呈现，不能成为第二次发送授权。私信进入后，本轮余下时间停止公开网页读取 | [完整的四次请求](../evidence/cognition/unicode/inline-example.json)、[同轮两条消息](../tests/test_inline.py)、[配对范围](slack.md) |

即使没有任务，也可以只读一段文字，在下一步打开一份旧记忆，随后改变想法。不要将此例作为调用顺序要求。系统没有最短字数、最低用量、目标情绪、指定关切对象或周期性联系义务。已有目标、历史中的说法和别人的消息不会自动变成权限。

原生 `context` 的最近轨迹、分层 recap 和 related memories 继续参与。模型可以从 `mem show` 或 `traj tail` 返回原文。记录观察和解释时可用 `traj append`。没有收到工具结果之前不应声称已经完成。`FINAL` 仅表示本段计算暂时结束，也可以保留未决问题、假设和下一次的线索。仅有交接和原生补记的 idle 不足以证明主动休息。[活动分类](../sandbox/night_review.py)使用步骤顺序和运行 ID 区分这几种情况。

即时答复仍可有要求简短的上游措辞，私聊 notes 也有压缩要求。两者均不出现在自主轮的系统指令里。`--inline 2` 和 `--inline 3` 可直接复核。原版开关关闭、有旧词的合成历史、兼容回执和测试的否定断言都要与生效指令分开检查。

## 操作者的四种上限

以下默认值来自 [limits.py](../pisces_h01/limits.py)。指定时段策略只在操作者认可的本次授权内生效。没有改高默认权限或自动生成下次授权。

| 参数 | 默认值或范围 | 实际作用 |
|---|---|---|
| `ordinary_effort`、`autonomous_effort` | 分别为 `high`、`max`，可各自选 high 或 max | responder、notes、辅助压缩等一般调用用前者，自主 Monolith 用后者。模型目录不提供请求档位时停止。传递到 `turn/start.effort`，在用量行记录实际档位 |
| `max_output`、`ordinary_blocks` | 2048 和 3。范围分别是 1–2048、1–3 | 普通自主轮在上限内可自行结束。演示中的两次调用来自第二次主动给出 FINAL。普通请求工作进程仍有 63 秒上限 |
| `shared_max_output`、`shared_timeout` | 默认 2048、63。可分别配置为 1–10000、1–300 | 只在已授权私有共享时段、系统指令摘要匹配时扩大。此次时段是 10000 和 300。计时从准备请求开始，按可验证的流式进展重置 |
| `shared_requests`、`shared_seconds`、`shared_rounds`、`rest_seconds` | 服务器操作员配置默认分别为 180、10800、36、300。可收窄至 1 次、200 秒、1 轮和更长的休息 | 请求数包含私聊、原生整理和自主活动。旧授权省略轮间休息时沿用 300 秒。新建合成任务默认零间隔，正式配对实例沿用已签署的轮间设置。后端的最小请求间隔单独检查 |

**接收上限的含义。** 适配器在提交前限制原生命令请求中的参数，同时在实际请求中说明剩余调用和接收上限。官方客户端的 `turn/start` 没有受支持的服务端硬输出或货币限额。回执中的输出用量含推理部分，超限则拒收整条，不能执行、退款或默认为零消耗。可见字符串另外受字符、字节、帧和上下文上限约束。详见 [native_reply](../pisces_h01/codex_rpc.py)、[模型边界](../pisces_h01/native_model.py) 和 [超限试验](../tests/test_controlled_stop.py)。10,000 的单位为每次共享自主请求的总输出 token，不是整轮限额，也不是要求写满的篇幅。

以下检查只读取和解析，不安装配置，不启动模型。在 `contrib/pisces-h01` 下执行。

```bash
deploy/pisces-focus --controls
printf '%s\n' '{"ordinary_effort":"high","autonomous_effort":"max","ordinary_blocks":3,"max_output":2048,"shared_max_output":10000,"shared_timeout":300,"shared_requests":180,"shared_seconds":10800,"shared_rounds":36,"rest_seconds":300}' |
  deploy/pisces-focus --validate-controls
```

两者退出 0，`started=false`，`provider_output_cap=false`。持久配置入口为受信 root 进程读取的 `/etc/pisces-h01/cognition.json`，必须是受控目录下的单链接普通文件，属主 root，0600，最多 2048 字节。不要使用来自模型环境的变量配置预算。没有安装该文件时可用[绑定截止时间和旧检查点的单次策略](slack.md#新时段直接启用优先查收)。两种配置不叠加。对已有身份，先查 `--status`，不要把新的 10800 秒套在旧授权上。`Limits.narrow` 只允许未来分配器收窄边界，未实现 H02 内生动机。

## 如何判断一轮为什么结束

- `voluntary_final` 表示在仍有余量时给出 FINAL。`final_at_limit` 发生在最后一次机会，不能据此判断她本来是否愿意继续。`call_limit_without_final`、`native_error`、`final_with_error`、`no_final` 单列。
- 时间控制见 [IdleClock](../pisces_h01/codex_rpc.py)。当前线程和请求的非空模型增量或严格增长的输出用量能重置空闲计时。只保留信号数量和时间，不保存流式私有推理。保活、重试、空白、相同的用量、其他请求或手机消息都不能续时。若服务长期不提供可观测增量，也会被判无进展。
- `provider_idle_timeout`、`provider_window_deadline`、`window_margin`、`provider_output_limit` 和 `provider_network` 分开记录。最后一项不能单凭时长归因于模型。外层保留 30 秒，内层另留 90 秒退出和保存。采用 300 秒空闲上限时开新轮至少需 440 秒，进入下一次请求前至少需 420 秒。任何进展都不能推迟绝对截止。暂停、停止、容量和外部失败也可以提前结束。
- `--brief` 与 `--timeline` 看实时时段，`pisces-review --metrics`、`--latency` 只核对已封存回执。一个活动未完成时，预留次数可能大于封存调用。不要删除保护标志。对第一轮因缺少上下文回执而中止的极窄情况，见 [人工接续](night.md) 和 [核对代码](../sandbox/projection_stop.py)。先核对原期限、全部扣账和无消息副作用，不能重放、自动续期或补发。

[受信时段](night.md)、[Slack](slack.md) 和 [观测站](../monitor/README.md) 分别管理预算、接收和只读展示。关闭观测站不会暂停模型。停止时段不等于撤销已登录的浏览器。只读站点不提供读取未封存目录、私有推理文本或消息正文的接口。

## 运行核验

在完整 Git 检出、普通用户和可用的网络命名空间中执行。需要 Bash、Python 3.10+、Git、Bubblewrap 和 [项目依赖](../README.md)。所有示例都是隔离的离线验证。

```bash
set -euo pipefail
export PYTHONPATH=tests
export H01_EVIDENCE="$(mktemp -d)"
python3 -B tests/reap.py python3 -B -m unittest -v test_cognition test_inactivity test_controlled_stop test_inline test_low_context test_text_transport test_presentation_stop test_prompt_archive
python3 -B tests/reap.py python3 -ISB tests/check_long_turn.py --continuous
python3 -B tests/reap.py experiments/render-private --offline > "$H01_EVIDENCE/window.json"
python3 -B tests/check_evidence.py
```

在 [operator-check.json](../evidence/cognition/operator-check.json) 内，`suites` 保存各发布版的独立退出码和最后一版的逐项方法名。`slow` 在已锁定树上用真实墙钟等待 394.041 秒，5 次进展，原生调用两次，主动暂停、用量及重放核验通过。慢调用的 provider 及用量为显式模拟。`inline` 的两条私信在同一原生运行进入不同请求，一次选择不回复、一次模拟投递，没有外发。`before` 和 `after` 保留低资源时书架来源消失的失败与复测。`projection_stop` 使用旧版真实控制器和新版命令，跨越 301 秒，四次丢失的请求仍计入账本，7 种不一致输入被拒绝。

前一个 `497f165` 全套测试在加入私聊前的原生答复出现一次 `native_error`，163 项通过，1 项错误。`97ccd0c` 调整首个答复完成后的收尾时点，`2d3f3ac` 修正低资源时的上下文。后者完整发现 172 项通过，未跳过。一次在变动的开发树中进行的长测试失败，保留在报告里，后续只采用固定检出复核。以上结果均不能证明所有上游时序竞争已经消失。
