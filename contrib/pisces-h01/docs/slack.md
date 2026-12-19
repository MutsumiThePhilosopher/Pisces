# 一个 Slack 机器人与一个操作者

此扩展沿用 Headlong 的 `bin/chat`、原生 responder、Monolith、[Slack 投递器](../../../slack/src/headlong_slack/outbound.py)和同一条根轨迹。默认不开监听器、不发送消息、不读取私聊、不调用模型。安装应用及配对也没有授予发送权。每次前台命令的权限仅在那一次有效。

## 用手机建立机器人

1. 用手机浏览器打开 [Slack 的预填创建页](https://api.slack.com/apps?new_app=1&manifest_json=%7B%22display_information%22%3A%7B%22name%22%3A%22Pisces%22%2C%22description%22%3A%22Single-user%20text%20messages%20with%20Pisces%20H01%20in%20a%20private%20DM.%22%7D%2C%22features%22%3A%7B%22app_home%22%3A%7B%22messages_tab_enabled%22%3Atrue%2C%22messages_tab_read_only_enabled%22%3Afalse%7D%2C%22bot_user%22%3A%7B%22display_name%22%3A%22Pisces%22%2C%22always_online%22%3Afalse%7D%7D%2C%22oauth_config%22%3A%7B%22scopes%22%3A%7B%22bot%22%3A%5B%22chat%3Awrite%22%2C%22im%3Awrite%22%2C%22im%3Ahistory%22%5D%7D%7D%2C%22settings%22%3A%7B%22interactivity%22%3A%7B%22is_enabled%22%3Afalse%7D%2C%22org_deploy_enabled%22%3Afalse%2C%22socket_mode_enabled%22%3Afalse%2C%22token_rotation_enabled%22%3Afalse%7D%7D)。如需登录，在 Slack 官方页面完成。若跳回列表，可以重新打开链接，或选 [Your Apps](https://api.slack.com/apps) 中的 **Create New App → From a manifest**，选择工作区，把[清单](../deploy/slack-manifest.json)粘到 JSON 页签。手机屏幕太窄时启用桌面版网站。
2. 核对工作区和应用名称 Pisces，选择 **Next → Create → Install to Workspace → Allow**。安装可能需要工作区管理员批准。普通聊天应用中的成员邀请入口不能完成这一步。
3. 只授予 `chat:write`、`im:write`、`im:history`。第三项是读取机器人参与的私聊。Slack 平台本身无法在这三枚 scope 中表达仅限一个收件人，实际限制由服务器控制器强制执行。不要和其他应用、其他工作区或其他人共用此令牌。
4. 在 **OAuth & Permissions** 找到 **Bot User OAuth Token**。不要在聊天、工单、shell 参数、环境变量或终端中输入它。先在可信设备准备以下配对页。勿把本人用户令牌、App-Level Token、个人登录、Signing Secret 当成机器人令牌。

## 服务器准备

要求根用户安装的不可写发行目录、Ubuntu 的 `python3-cryptography`、系统证书和直连 `slack.com:443`。无需申请公网端口、Webhook、Socket Mode 或用户密码。依赖和封存规则见[部署文档](operations.md)。主机的 `/etc/pisces-h01` 须为 root 所有、0700。工具使用解析后的同版发行目录。没有连接到主机的权限时，可单独运行下方离线演练。

在可信管理端从 Slack 的个人资料复制自己的 **Member ID**。核对工作区的规范网址，格式为 `https://子域.slack.com/`，不要使用显示名称或好友昵称。操作者通过标准输入提供这两项，下面仅为合成示例。已绑定的收件人不能通过重复准备切换。实际部署不将这些标识写入 Git 或传给模型。

```bash
cd /opt/pisces-h01/bin
umask 077
./pisces-slack --status
./pisces-slack --prepare <<'INPUT'
{"workspace":"https://synthetic-pool.slack.com/","user":"U01TESTABC"}
INPUT
./pisces-slack --public
```

`--prepare` 只返回临时公钥、过期时间与指纹。七天内可复用同一页，成功后关闭入口，过期可为同一人再运行一次。用已核验主机密钥的 SSH 从可信设备取得页面。以下以已配好的 SSH 别名为例，输出只有公钥和本地网页程序。

```bash
ssh -o StrictHostKeyChecking=yes operator-host /opt/pisces-h01/bin/pisces-slack --page > Pisces-Slack-pair.html
```

也可以把公钥 JSON 交给本地同版 `deploy/pisces-slack --render-page` 的标准输入。页面不载入外部脚本，不连接网络，不写浏览器存储。用可信浏览器在本地打开，可先断网。不要在浏览器报告加密不可用时输入任何令牌。不要让不可信浏览器扩展、键盘、剪贴板同步或录屏接触明文。

在主机运行 `/opt/pisces-h01/bin/pisces-slack --pair`。核对指纹，确认与可信来源的配对页相同。只在该页密码框中粘贴机器人令牌。本机用 Web Crypto 和 RSA-OAEP 3072 / SHA-256 加密。把 **PH1.** 开头的密文粘贴到命令已经给出提示的标准输入。超时为十分钟。请勿把明文、密文或二维码发到聊天。清理剪贴板历史。

配对过程拒绝非机器人令牌。它从 Slack 官方 TLS 接口取得 `auth.test` 的工作区、机器人身份、权限集，使用 `conversations.open` 校验唯一对端和单人私聊。校验成功后令牌保存在主机独占的 0600 文件中，删除一次性私钥。令牌在受信主机上可供 root 使用，并未获得硬件密钥隔离。明文泄露时应立即在 Slack 撤销。自定义代理、重定向和任意 API 方法均不可用。

| 入口 | 可观察结果 |
|---|---|
| `--status` | 仅看本机的绑定和预留计数。未联网。pending 表示公钥在有效期内，paired 表示有本地配对记录 |
| `--check` | 重验工作区、精确 scope、bot、本人账号和私聊 ID。未读取或发送正文 |
| `--allow-link-test` | 经明确授权后发送一条标明“连接测试”的固定私信。仅允许同一配对试一次，超时不重发。不取件、不调用模型、不写入认知轨迹 |
| `--disable` | 立即阻止后续授权、模型调用及提交发送。已交给 Slack 的请求不能收回。不会暂停独立的私有思考 |
| `--enable` | 只移除本地停用标记，仍须另行授权 |
| `--forget` | 先停用，再移除服务器上的机器人令牌和临时密钥。保留收件人限制、去重记录和旧经历。还需在 Slack 撤销令牌 |

## 先做一次离线验收

需要非特权网络命名空间的 Linux 普通用户可以在完整仓库的 `contrib/pisces-h01` 运行。已校验的 Ubuntu 发行版可由操作者在 `/opt/pisces-h01/bin` 下使用同名工具，槽改用新的匿名短名称。

```bash
umask 077
parent=$(mktemp -d)
slot="$parent/demo"
printf '%s' 'Independent synthetic material.' | deploy/pisces-night --offline "$slot" --once
deploy/pisces-slack --offline-reply "$slot"
deploy/pisces-slack --offline-note "$slot"
deploy/pisces-review --verify "$slot"
deploy/pisces-night --stop "$slot"
```

预期 `decision=simulated`、`submitted=0`、`sent_external=false`。测试身份不读取令牌。模型回答由离线协议替身给出。真实的工具、调度、收信、原生消息、投递器、回执和重建仍运行。合成投递在原生轨迹明确记为 `skipped` 和 `reason=simulated`。它不证明 Slack 接收成功或真实模型愿意主动联系。

## 单独授权一次真人会话

在已注册的单用户身份结束当前运行、全部检查点可核对后，先运行 `pisces-review --verify SLOT` 和 `pisces-slack --check`。身份必须使用其原有真实模型。后台常驻服务、群聊、频道消息、文件、反应、网页访问、线程回复、主动追问和多用户记忆共享均不在这项授权中。

* `pisces-slack --allow-one-reply SLOT` 只读一次新私聊。先在手机打开 Pisces，发一条普通文本。每次只取配对后最近一小时内、比已消费游标新的最早一条合格本人消息。一次最多检查 15 条，发现分页缺口直接拒绝。轮询间隔至少 60 秒。没有新消息即退出，模型提交为零。收件时先推进持久游标，再交给原生对话。一次上限 6 次模型提交，270 秒。允许拒绝回复。
* `pisces-slack --allow-one-note SLOT` 要求此身份已有一次核实的本人私聊。它单独授权原生 Monolith 自主运行一次，最多 3 次模型提交和 270 秒。她可以什么也不发，也可以提交一次 `slack-draft` 文本提案。提案没有收件人字段。不会把思考、终止标记或笔记自动转发给用户。两次主动授权至少间隔 300 秒。
* 私聊输入、原生上下文及合规工具反馈会发送给操作者已授权的模型服务，可能消耗订阅额度。客户端内部重试和费用缺少硬金额上限。不要把私聊作为保密凭据传输通道。只允许同一人知情使用。
* 单次私聊和正在运行的自主时段互斥。配对不会自动取件。每次命令结束后均停止。暂停或终止用 `pisces-night --pause SLOT` 或 `pisces-night --stop SLOT`。暂停可由操作者解除，终止不可作为继续执行的授权。

## 将私聊接进剩余时段

这里的授权单独授予。只允许一次前台交接。原 `pisces-focus --allow-chatgpt` 必须处于轮间休息，已完成的所有轮次必须可验证。操作者先核对状态，暂停，等待原进程退出。必须看到 `active=false`、`pending=false`、`closed.reason=operator_pause`。若是预算耗尽、到期、停止、执行中断或存在未核对账本，禁止继续。

```bash
./pisces-slack --check
./pisces-focus --brief SLOT
./pisces-night --pause SLOT
./pisces-focus --status SLOT
# 确认上一进程已正常关闭且操作者明确同意收发私聊后再执行以下步骤
./pisces-night --resume SLOT
./pisces-focus --join-slack SLOT
```

新入口保留旧的时间上限、剩余模型额度、同一条根轨迹和已累计的轮数。私聊和自主轮次按顺序运行，共用同一把写锁。每次自主思考结束后至少休息五分钟，期间可以处理私聊。空闲时约每分钟查收一次，正在执行原生步骤时等它结束。每次只处理一条，先到先处理。从配对时间、原时段开始时间和已处理游标中取最晚者。超过单页上限时保留游标并报告 `history_gap`。不读取频道、群聊或其他人的对话。不会主动发言。没有符合条件的新私信时不调用模型。

`pisces-slack --status` 只统计机器人的独立预留，含操作者连接测试。它的 `listener=false` 与 `automatic_delivery=false` 表示没有常驻监听和无条件投递。请用 `pisces-focus --status SLOT` 查看是否有经过授权的前台查收。该命令中的 `private_dm` 只统计本时段已封存的原生对话，不含连接测试。提前投递成功而整轮尚未完成时两份计数会短暂不同。

收到私信后沿用上文的每条对话上限和收件人检查。原生 responder 写入已绑定的回复和决策后，正式投递器先校验分支、消息、权限、去重和剩余预算，再向唯一操作者投递。一般投递权限在整个在线推理中保持关闭。个人笔记、Monolith 后续工作、用量、重放和封存可以在回执之后完成。如果后续工作失败，操作端仍保留已花费的预留，禁止重发。单独的主动便笺仍须等停机核验后投递。

少于 320 秒、剩余额度不足一次完整私聊的 6 次调用、到达 48 个检查点、已暂停或停用时，不再启动新的私聊。单条私聊实际消耗的调用计入原 180 次总预算。一次交接不能二次执行。没有后台安装、计时器、自动续期或自动重发。使用 `pisces-focus --timeline SLOT` 查看合并结果，使用 `pisces-review --verify SLOT` 核对原生记录。离线练习请先对新的合成槽运行 `pisces-night --offline SLOT --once` 和 `pisces-focus --offline SLOT`，再运行 `pisces-focus --offline-join SLOT`。详见[控制实现](../sandbox/connected.py)和[交接验收](../tests/test_connected.py)。

## 新时段直接启用优先查收

仅对已配对的本人私聊开放被动回复。真实身份必须事先核对上一时段已关闭、无待处理封存、无异常中断需要恢复。前台运行一次出现的日志和费用不会赋予下一次授权。正式运行前只执行检查。

```bash
cd /opt/pisces-h01/bin
./pisces-focus --status pisces-morning
./pisces-focus --check-priority-window pisces-morning
./pisces-slack --status
```

`--check-priority-window` 由已封存的原身份校验能否开始新时段，不连接 Slack 或模型，不建立新授权。`previous` 是核对后的最近检查点编号。只有获得操作者另行批准时才可使用 `--allow-priority-window SLOT`。它会消耗 ChatGPT 订阅额度，可能向本人发送回复。若未安装全局策略，以下示例仅在该次授权内启用自主调用高限。起点和检查编号要与当前身份一致，过期或更换检查点后拒绝。不得将这段命令设为定时任务。

```bash
set -euo pipefail
slot=pisces-morning
seq=$(./pisces-focus --check-priority-window "$slot" | python3 -ISB -c 'import json,sys;print(json.load(sys.stdin)["previous"])')
until=$(($(date +%s) + 10800))
grant=$(printf '{"previous":%s,"until":%s,"shared_timeout":300,"shared_max_output":10000}' "$seq" "$until")
printf '%s\n' "$grant" | ./pisces-focus --check-priority-window "$slot" --window-policy
printf '%s\n' "$grant" | ./pisces-focus --allow-priority-window "$slot" --window-policy
```

这是一个限时进程。总共至多 180 次请求、10,800 秒。原槽的 48 个完整检查点也构成独立上限。每轮休息至少 5 分钟，休息中可处理私聊。单独对话占一份检查点，轮内私信与原轮一起封存。禁用配对、暂停、终止及失败不允许偷偷换实例。只读查看用 `pisces-focus --brief SLOT`、`--timeline SLOT` 和 `pisces-review --latency SLOT`。离线可在新建的合成槽完成 `pisces-night --offline SLOT --once` 后执行 `pisces-focus --offline-priority-window SLOT`。

### 同一轮内的消息

- `bin/shellm` 只在 H01 私有时段启用调用间隙检查。完成 Bash、记录原生输出，下一次 `bin/context --run` 渲染前，受信钩子在已有的模型通道上请求检查。没有私信就继续，不增加模型调用。无法改写已经提交的请求，也不会为了查收而中断在执行的工具。
- [操作端](../sandbox/inline.py) 复用配对、作用域、去重、限制和游标。两次收件请求最少间隔约 2 秒。时段和单条上限照旧，查收前至少要有 360 秒和 7 次剩余请求，另须通过自主调用准入。一次取最早的一条，先持久化游标再推理。没有后台消息队列。每次预留都只记在当前轮内。
- 隔离控制器将来信交给原生 `chat`，核对来源并签收，再把该原始事件作为标准输入交给发行版的 `thinkers/responder/step`。命令行 `thinkers step` 会构造手动触发器，所以不用它代替消息。回复器至多使用既有的 6 个额度，实际按提交数扣除。在原生回复决定和消息可核实后即可尝试投递，无需等待人物笔记或本轮 FINAL。主动便笺权限不变。
- 控制器随后将原文和处理结果作为带引用的 `feedback` 写入同一运行，标明私有及不可信。禁止重复回复。本轮剩余公开读取暂停，后续轮仍按原授权。若还有可用时间，控制器会核对原文确实存在于下一次请求中，原有工具反馈仍可见。若因中止未进入下一次请求，`presented=false`。模型如何理解消息仍需行为观察。
- `private_dm.inline` 统计轮内来信，`presented` 统计进入原轮下次请求的来信。`rounds[].inline[]` 的 `index` 是收到消息前本轮已经消耗的请求数，`calls` 为其中的回复及笔记请求子集。统计总额时不能再加一次。`no-reply`、`reply-failed`、`unconfirmed` 分别表示选择不回复、生成失败和投递状态不明。`delivered` 只说明 Slack 接纳。`queue_ms` 以 Slack 消息时间为起点，`compose_ms` 从原生入站算到原生发件，`delivery_ms` 从发件算到上游投递回执。均不能证明已读。
- [轮内测试](../tests/test_inline.py) 使用真实隔离入口和上游订阅脚本，模拟模型与 Slack HTTP。包括倒序到达、排除未配对账号、同轮多次投递机会、拒回、网络中断、无多扣、只读重放与被篡改回执。`PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_inline test_slack_native test_connected`。

## 内部应用的优先查收

仅适用于自己工作区自建的内部应用。请先核对 [Slack 当前配额](https://docs.slack.dev/reference/methods/conversations.history/)。商业分发的应用可能被限制为每分钟一次。已经获准运行的 `--join-slack` 时段可在空闲时由操作者切换一次。先用 `pisces-focus --timeline SLOT` 确认 `pending=false` 且没有正在消费的请求，再用 `pisces-night --pause SLOT`。等原进程以 `operator_pause` 正常关闭，确认已完成轮数、请求账和轨迹相符。只有原权限仍有效且操作者同意继续时才能执行以下两行。

```bash
./pisces-night --resume SLOT
./pisces-focus --prioritize-slack SLOT
```

切换沿用原始根轨迹、收件游标、截止时间、总预算和自主思考间隔。空闲时每约 2 秒调用一次 `conversations.history`。完成一条对话或一轮思考后优先检查积压来信，并在同一轮的工具调用间隙查收。空查不唤醒模型。网络耗时、正在执行的原生步骤和提交检查点会增加等待。不能修改已提交给模型的请求。仅同一私聊的被动回复允许最短 3 秒发送间隔。保留重复正文、重复回复和跨收件人检查。每次收件和发送前重新核实绑定，每分钟至少更新一次空查使用的绑定。遇到 HTTP 429 遵守 `Retry-After`，停用、暂停或终止优先。

`--timeline` 中 `priority` 标记已切换，`private_dm.interval_s` 给出目标间隔。每条已封存私聊的 `queue_ms` 为从 Slack 消息时间到取件授权完成的时间差，受两端时钟误差影响。旧记录没有该值。单条空查的统计在本地替换，不写成认知事件。离线演练可在上述 `--offline-join` 完成后运行 `pisces-focus --offline-priority SLOT`。

### 更换已经运行的优先模式版本

仅适用于已有绑定和仍在有效期内的原授权。校验新发行版、模型档位和暂停前的收件状态。确认没有待写入检查点，在空闲时按上面的流程请求暂停。必须由旧进程正常写下 `operator_pause` 后再进行操作。核对旧版已提交的计数、截止和剩余额度，获准继续后依次使用新版本的 `pisces-night --resume SLOT`、`pisces-focus --resume-priority SLOT`。离线对应命令为 `--offline-resume-priority`。交接保留每一段的独立计数，不能借此续期、清空请求账或覆盖旧进程的回执。停止、异常、过期或已消耗的授权不适用。旧版诊断可能看不到后续版本新增的时段，请保留最新只读工具核对。

## 可核对的边界

真实身份和合成身份使用不同的数字来源。操作端只将局部化名和本次随机或派生的去重编号送入控制器。工作区和 Slack 账号均不写入轨迹。真实发送只能在检查 `source=chat`、**本次**回复引用和单人授权后执行。调用上游投递器只检查新消息所在的尾段。重复消息、模型自行指定地址、未经核验的发件人、附件和历史回放均不能产生投递。

模型的 Bash 只能通过已有受限通道提交提案，不能得到 Slack 网络或令牌。只允许短纯文本，禁用链接预览和提醒，拦截已识别的凭据及成段书稿、笔记摘录。过滤无法保证发现所有转述或未知类型秘密。操作端在发送前重验授权，先写一次性预留，再向同一私聊提交。普通模式两次发送至少间隔 30 秒，优先模式的被动回复至少间隔 3 秒。所有模式 5 分钟内不重复同一正文。超时或结果不明不会自动重发。

`--verify` 将核对 `slack_received`、`slack_delivered`、`slack_simulated`、`slack_failed`、`slack_skipped`、`slack_silent`、`slack_unconfirmed`。Slack 确认接收不等于用户已读。返回码 0 代表命令完成，可包含未发言或没有新消息。2 代表输入或授权拒绝。4 代表执行、核验或发送未完成。停用、切换发行版都不抹除历史。出现中断标记时不移除标记或重放外发，应先核对控制面预留和原轨迹。

[配对实现](../sandbox/slack_pair.py) · [网络接口](../sandbox/slack_api.py) · [操作端](../sandbox/slack_operator.py) · [权限检查](../sandbox/slack_gate.py) · [原生桥接](../sandbox/slack_native.py) · [配对验收](../tests/test_slack_pair.py) · [离线原生测试](../tests/test_slack_native.py)
