# 安装、启停与回滚

默认配置关闭 H01 和所有外部投递。安装、验证清单、读状态都不会启动正式身份。本项目只对新的单用户研究目录或知情共享的合成实验负责。原生历史可以在同一身份内被回看，没有实现多人隐私硬隔离。

## 自主思考的间隔

按后续要求取消 H01 的指数退避。所有使用 [H01 启动配置](../sandbox/profile.py) 的原生调度循环从第一次空闲、仅产生思考或自发运行失败起，固定安排 **5 秒** 等待。该值取原版第一个正间隔，避免无间隔空转。这里指本轮结束至下次到期，不含生成、工具执行与调度耗时。观测和实际工作保留原生即时触发，受限候选只能申请提前唤醒。用户消息仍由 responder 处理。

等待不占用调度器。连续空闲时固定间隔可能更快用完额度。暂停、停止、时间上限和调用数控制不变，不能用固定间隔绕过。安装未启用 H01 时和 H00 对照均沿用上游设置。切换版本前先停止原运行，旧轨迹和状态文件无需删除。[原生定时器测试](../tests/test_cadence.py)验证关闭时不覆盖定时参数，并在独立身份读取连续三次实际到期值。

## 选一条路径

| 目标 | 进入方式 | 状态与授权 |
|---|---|---|
| 比较原始 Headlong | 单独的 H00 checkout | 不加载 H01。对照必须保持相同模型和安全边界 |
| 查看事件、测试单步、禁用和重放 | [离线示例](../examples/offline.sh) | 普通用户，受限的临时实验室，显式开关 |
| 受限主机做一次端到端验收 | `deploy/sealed-lab feedback` | 先挂载固定数量的独立工作区，再降权。全程离线，临时轨迹 |
| 真实 dispatcher、Bash 反馈及本地回复 | `deploy/chatgpt-session --offline-overlap` | 模拟官方协议，额外并发观测，无网络和账号 |
| 一条本地输入，跨次保留经历 | `deploy/local-run --offline-new / --offline-resume` | 每次前台运行，操作者独占私有槽。仅用合成消息 |
| 单用户限时自主运行 | [一次授权及读写](night.md) | 独立 900 秒间隔，结束即停。前台对话另行授权 |
| 已结束的单用户槽再思考一轮 | [接续检查](night.md#时段结束后单独唤醒一次) | `deploy/pisces-wake --offline-follow SLOT` 沿用已核实的经历。真实模型需要单独授权 |
| 已结束的单用户槽在一个时段内连续运行 | [整段共享预算](night.md#三小时内自主结束每一轮) | `deploy/pisces-focus --offline SLOT` 试跑一次。在线时每轮结束后休息五分钟 |
| 官方 QQ 登录准备 | [私有终端扫码](qq.md) | 验证空的官方登录窗口，账号与投递不由窗口授权 |
| 仅向本人发送 Slack 私聊 | [单人私聊](slack.md) | 独立机器人、一次性配对、每次授权一轮，与私有运行互斥。停用用 `pisces-slack --disable` |
| 真实行为比较 | [本地 GGUF 运行器](experiments.md) | 另行授权、独立硬预算、隔离 CPU 推理 |
| 使用已有 ChatGPT 登录 | 本页的受控接入 | 仅在独立授权后。完整合成对话的真实试跑未通过，不能据此推断长期稳定性 |

## 固定版本与导出

在新的工作目录用完整 Git 克隆。不要在现有 Pisces 或 N 系列目录里重置、切分支、覆盖安装。以下命令使用公开分支，保留主分支和旧身份。先比较 `rev-parse HEAD` 和交付报告所列 SHA。若分支已更新，只在新副本按报告中的完整 SHA 签出，再继续。

```bash
git clone --branch pisces/h01 --single-branch https://github.com/MutsumiThePhilosopher/Pisces.git h01-source
cd h01-source
git status -sb
git rev-parse HEAD
git rev-parse '1bec519005db0d7c61d1dd8efb9ce545e79df8eb^{tree}'
```

预期基线树为 `3912e83fb625f68e16b09b8b9a82ebc61504fdec`。来源与原版提交的关系见[核验记录](upstream_mapping.md)。用受支持的 Python 3，导出需要已回补 `tarfile.data_filter` 的版本。双后端和完整回归使用 Python 3.12。`asyncio.timeout` 及 `BaseException.add_note` 从 3.11 起提供，旧版基础命令的 3.10 说明不涵盖这些路径。下面用 Ubuntu 24.04 的系统 Python 或等效依赖。普通用户可先在本地导出和验证。

```bash
sha=$(git rev-parse HEAD)
dist=$(mktemp -d)
release="$dist/$sha"
contrib/pisces-h01/deploy/install "$release" --commit "$sha"
"$release/contrib/pisces-h01/deploy/install" --verify "$release" --commit "$sha"
```

[安装器](../deploy/install)只接受干净的固定版本后代，在仓库外新建目录。它验证变更只涉及扩展和一个核心文件，保留文件执行位，并生成 `H01-RELEASE.json`。已有目标会被拒绝。校验清单用于发现部署偏差，信任起点仍为从独立途径核对过的 Git 提交和部署包摘要。导出包不带 `.git`，原版对照、全量回归和生成下一版应在完整 checkout 执行。升级时使用另一个新 SHA 目录。

## 普通用户的离线检查

使用新 HOME，绝对路径与默认权限。先检查 `admin/headlong-h01-lab preflight`。若 `isolated_blocks=false`，不要改用宿主机执行模型代码。若 `kernel_children=false`，本机缺少上游执行树终止所需的 proc 接口，不用于真实推理。以下命令从导出包的扩展目录运行。

```bash
cd "$release/contrib/pisces-h01"
umask 077
parent=$(mktemp -d)
examples/offline.sh "$parent/lab"
export HEADLONG_H01_CONTROL="$parent/lab/private"
bin/pisces-h01 status
bin/pisces-h01 doctor
```

需要继续同一个实验时，先检查剩余调用数、到期时间、身份范围和授权。仅限当前实验室。`resume` 不发放新额度。普通实验室的 `step` 是原生 `thinkers step monolith`，不启动长驻进程。使用[命令行手册](cli.md)调整参数并核对收据。

```bash
admin/headlong-h01-control enable
admin/headlong-h01-control resume
admin/headlong-h01-control sync
bin/pisces-h01 doctor
admin/headlong-h01-lab step "$parent/lab"
admin/headlong-h01-control pause
admin/headlong-h01-control disable
```

## 限制非特权命名空间的主机

Ubuntu 的安全策略可能允许执行 bwrap，仍禁止普通用户创建网络命名空间。上游 Docker broker、AppArmor、系统参数和网络策略都不需要改。已审查的导出包可放在 `/opt/pisces-h01/releases/<完整 SHA>` 下。目录与所有祖先由 root 拥有，非属主不可写，复制前验证来源，目的地必须是新目录。使用主机已安装的 systemd、setpriv、Bubblewrap、libseccomp 和 Linux 进程树接口。root 仅供受信操作者预先设置隔离环境。严禁将不可信分支作为 root 执行。

通过独立渠道传输经验证的导出包和校验值。以下命令在受信主机运行，`sha` 为已核对的完整提交。若 `staged` 是已核对的、由管理员控制的本地导出目录，可按以下步骤安装。远端无需运行仓库的通用初始化脚本。

```bash
set -euo pipefail
test -n "$sha" && test -n "$staged"
[[ $sha =~ ^[0-9a-f]{40}$ ]]
release="/opt/pisces-h01/releases/$sha"
sudo install -d -m 0755 /opt/pisces-h01/releases
sudo mkdir -m 0755 "$release"
sudo cp -RP --preserve=mode --no-preserve=ownership "$staged"/. "$release"/
cd "$release/contrib/pisces-h01"
sudo -u nobody ./deploy/install --verify "$release" --commit "$sha"
sudo ./deploy/sealed-lab confined
sudo ./deploy/sealed-lab feedback
sudo ./deploy/sealed-lab feedback-control
sudo ./deploy/chatgpt-session --offline-overlap
```

程序验证所有权和不可写条件，使用受限的瞬时单元和空白 tmpfs，控制器降为 UID 65534、无能力、禁止提权、无外网。每个 Bash 执行槽有独立命名空间、进程限制和 seccomp。模型不能打开新套接字、挂载、创建链接、访问控制目录或传入任意宿主机路径。子进程只通过继承的匿名连接请求允许的原生轨迹追加。控制器另有预算及提供商连接，执行槽不继承。单条 Bash 仍按原生 15 秒上限执行。默认离线验证不会创建持久服务或监听端口。

[guest-lab](../deploy/guest-lab) 与 [kvm-lab](../deploy/kvm-lab) 是附加的 Linux 内核比较工具。它们不属于正常部署所需组件。禁止在宿主机单独运行任何 guest init。慢速虚拟机并非衡量模型时延的依据。

## 只在本地接续一次原生对话

这是一条前台控制命令。它经原生 `chat send` 加入单条本地输入，允许 responder 自行决定回复或不回复，保留人格笔记、Monolith 的思考及工具结果，等待在途步骤完成后停止并核对账本。命令不建立聊天服务器、不主动联系任何人。只在判定成功后向操作者返回 `result.reply_text` 或 `no-reply`。标准输出应和轨迹一样私密。不要提交实际聊天记录、密钥或第三方资料。

以下为普通用户的合成测试，使用不含已有身份的新目录。第二条命令需要上一条通过。

```bash
private_parent=$(mktemp -d)
slot="$private_parent/local"
printf '%s\n' '{"text":"Synthetic request one. Please acknowledge."}' | deploy/local-run --offline-new "$slot"
printf '%s\n' '{"text":"Synthetic request two. Please acknowledge."}' | deploy/local-run --offline-resume "$slot"
deploy/local-run --status "$slot"
```

在上述 systemd 部署中改用 `sudo ./deploy/local-run` 和未使用过的非个人短标签作为 `slot`。标签匹配 `[a-z][a-z0-9-]{0,30}`。仅接受专用的 `/var/lib/pisces-h01-local` 根目录。状态查询不读消息、不登录、不启动模型。

- 每个槽固定单一模型和算法，离线槽不可切到线上。每次最多 6 个请求、6 个隔离执行槽、270 秒。服务商计费和底层重传不受客户端金额硬上限保护。
- 每次带输入的命令是独立的授权边界。旧预算保持暂停，计费账本累积。成功结束保留新的私有检查点。相同根轨迹按原字节前缀延续，投影由原始轨迹重建。原始凭据目录和个人 HOME 始终不挂载。
- 检查点包括私有签名材料和原生文本，不能分享。仅在独立降权进程内导入和保存，模型运行时不挂载历史检查点。保留上限为 16 次，每次最多 64 MiB 和 8192 个条目。越界即停止，旧检查点不自动删除。仅保留经核验的原生技能链接。
- 强制中断、保存失败或回执不一致会留下 `pending` 或未完整检查点。立即停止试用，由操作者核对已落盘的轨迹、调用量和最后成功的版本。当前实现没有自动修复、自动恢复或重试，最后一次中断的暂存内容可能丢失。不要把失败的一次当作从未计费。需要继续独立验证时用新槽。

## 可选的官方登录和模型接入

从已核验的 Linux x86_64 部署执行。`deploy/install-codex` 需要独立的联网安装许可，用固定 npm 发行包和二进制的 SHA-256 校验官方 CLI。它不会自动登录。登录命令为 `sudo ./admin/headlong-h01-chatgpt login`，仅操作者在自己的私有交互式终端操作。不要共享设备码、登录文件或订阅。用 `sudo ./admin/headlong-h01-chatgpt status` 核验是否已保存登录。网页显示完成仍需这一项为真。

- 官方 CLI 使用独立状态目录和动态用户。控制面从 root 私有策略 `/etc/pisces-h01/provider.json` 读取准确的 `model`，模式 0600。例如 `{"model":"gpt-6.1-terra"}`。没有隐式降级。`deploy/chatgpt-probe --catalog` 会联网检查可选模型，不发起对话。
- 当前模型适配器依赖专用受限路由。登录可选，模型检查必需。受信管理员单独配置 `/etc/pisces-h01/login-node.json` 和已验证的路由程序。严格模式只接受 [node_config](../admin/headlong-h01-chatgpt) 所列字段，临时加载一项已授权的配置。禁止传入整份订阅、远程脚本、监听器或任意代理配置。无需开启系统代理。
- 模型路径为 `bin/llm → adapter → headlong-h01-gate → 预留的匿名描述符 → 官方 app-server`。模型不获得登录文件、路由材料或直接工具权限。只接受一次结构化输出，原生 Bash 执行仍走既有受限通道。
- 单步诊断使用 `deploy/chatgpt-probe --allow-one-turn`。含工具反馈的完整合成试跑使用 `deploy/chatgpt-session --allow-synthetic-trial`。两者各自需要另行授权。完整合成试跑保留请求散列和计数，不保留原始输出。
- `deploy/local-run --allow-chatgpt-new SLOT` 和 `--allow-chatgpt-resume SLOT` 在对应的人工授权下会把单用户输入和该槽历史上下文交给官方客户端。该路径只完成过离线接续验证，尚未实测真实对话。严禁把离线命令替换成这两个选项后批量执行。若须强制服务商端金额上限，则不能用此入口。
- 临时单元与网络路由按运行创建，正常结束即退出。退出程序不能替代撤销账号授权，若只需停用请先停止所有调用并保留状态。需要注销时，由账号所有者使用官方账号管理流程，不拷贝、解析或公开认证文件。

## 通信边界

在支持的主机上可单独核验[官方 QQ 登录窗](qq.md)。这个界面使用新用户、私有桌面和临时终端，不能给下面的协议网关签发授权。

[QQ 操作工具](../admin/headlong-h01-qq) 仅限人工调用。`pair / verify / status / sample` 绑定桌面进程、明确设置的发送账号和唯一数字收件账号。昵称和托盘状态均不足以验证登录账号。重启、客户端切换或绑定冲突会拒绝。桌面可用性不能作为已收发的证据。

当且仅当操作者有符合平台规则的专用兼容网关，才有下面的验证路径。此分支没有部署网关、安装客户端插件、抓取会话数据或自动外发的程序。普通封闭实验室没有连接网关的路径。

| 单次操作 | 检查 |
|---|---|
| `pair DIR` / `verify DIR` | 私有标准输入 `label,owner,peer`，两个不同的数字字符串。目录不在身份内，首次只写一次 |
| `provision DIR` / `verify-transport DIR` | 先指定专用控制目录。前者从受保护的管道或文件接收 `port,certificate,bearer,webhook,expires`，后者无需输入。仅限 127.0.0.1 的 TLS 接口，证书为独立取得的叶证书 DER SHA-256。先固定证书再检查 `get_login_info`，最长一小时。网关自身也必须固定该登录账号并拒绝切换 |
| `accept DIR` | 校验原始请求体及协议签名，仅收授权好友私信中的单一文本段。防重复、时效及频率限制。真实原生消息与认证分开 |
| `review-reply DIR` | 输入回复步骤 ID，返回摘要。操作者应私下从原生轨迹核对正文与对象，不能盲签 |
| `approve-reply DIR` | 每次独立批准回复 ID 和正文 SHA-256。还需可见性、联系权、外发总开关、有效预算、最近五分钟的真实入站、固定登录及 30 秒限频。网关接纳不保证收件人读到。先留不可重复的保留记录，不确定也不重发 |
| `revoke DIR` | 撤销受限路由，即使注销或授权到期也可用。不清理账号、历史或配对 |

没有账号级、接收方级的可验证保证时，真实自动化为 BLOCKED。详见[测试](../tests/test_qq.py)。同一身份内的参与者并无完整隐私隔离，避免输入私人资料。禁止将密钥、验证码、登录数据、真实号码或私信带入公开证据。

## 停止、恢复和回滚

1. 前台临时会话使用 Ctrl+C 停止。若操作者已单独启动原生隔离 dispatcher，在该实验室对应的受信环境先 `admin/headlong-h01-control pause`，再 `thinkers stop --drain-timeout 18`。该命令异步清理，必须等 `run/dispatcher.token` 与 `run/step_pids` 消失。紧急停止可用 `thinkers stop --force` 和外层瞬时单元的停止权。暂停会封锁新请求，不能取消已经传输的请求。若有独立网关还应撤销授权。不要向无关身份发送停止命令。
2. 写完在途记录后 `sync`，`bin/pisces-h01 replay audit-new.sqlite` 只写新投影。用 `doctor` 核对摘要和日志长度。若主投影损坏，先停止并备份整个私有目录、轨迹、blob 与版本。按匹配的算法在独立副本中重建，切勿修改源 JSONL。丢失原 HMAC 密钥不能伪造重建。
3. `admin/headlong-h01-control disable` 后检查 `enabled=false`。切回原版时移除该实验专用的 hook、provider 与路径覆盖，使用原来未改动的 H00 发行目录和原有受信沙箱配置。不要把部分 H01 环境直接套到旧身份。默认不会迁移或改写旧 thinker 模板。
4. 保留新旧发行目录、历史、授权与预算审计。切回旧版不删除任何轨迹。早期 `h01/1` 实验请用原发行版只读核验，当前 `h01/2` 不会混写旧算法的投影。没有自动身份升级或自动常驻服务。

### Private reading card for an existing slot

Use `deploy/pisces-shelf --install SLOT < /private/card.json` while stopped.
The input is a single JSON object. Supply `sha256` of the UTF-8 text actually
offered after preparation, and `card` containing a short `title`, a `summary`
and up to eight entries in `starts`, each with `topic` and an existing 1-based
`page`. Prepare this file outside the repository with owner-only permissions.
`--status SLOT` prints the page and entry counts without echoing the book.
`--clear SLOT` removes the setting for future offers only. Exit 2 means the
check failed. The same state lock, subject binding, duplicate page checks,
document hash and secret screening apply to the metadata. Existing immutable
checkpoints are never edited. The next authorized wake or dialogue adds a
versioned offer. The selected card goes into the actual Monolith prompt and
`pisces-h01 shelf info` inside the isolated Bash environment. Prior offers
remain auditable. Supplying a card does not start a model, count as reading,
turn the book into direct observations or require the reader to take an action.

In a prompt, a workspace card or the output of `shelf info` and `shelf list`,
`draft_status` is `first_listing` for the initial offer. Later offers say
`unchanged_since_first_listing` because the draft bytes must match the
original. This says nothing about whether a particular page was read.
The card and public reports have their own provenance and can change.
The numeric `edition` in the audit log counts shelf registrations. Historical
prompts and receipt hashes retain their original values on replay.

### Search and browse public text

On the verified Linux operator installation use `deploy/pisces-web --enable SLOT`.
This grants at most four anonymous public reads per subsequent separately authorized
personal session. It creates no dispatcher or paid grant. `--status SLOT` reports
the cap. `--disable SLOT` revokes future requests even during a session. A request
already sent to a destination cannot be recalled. Disabled by default. Independent
of the fixed public snapshot imports. Real access is never implicit in offline
tests. Explicit diagnostics without ChatGPT or existing identities are
`--allow-public-check` (two URLs) and `--allow-public-trial` (a fresh synthetic
identity, the native Monolith, a simulated provider and real internet reads).
They return 0 on success, 4 on incomplete coverage, 2 on invalid operation.

Inside an authorized Headlong Bash block:

    printf '%s\n' '{"query":"how do rainbows form"}' | pisces-h01 web search
    printf '%s\n' '{"url":"https://example.org/","page":1}' | pisces-h01 web open

Search accepts 1 to 72 printable characters in the query, including spaces.
An overlong query returns `search_query_1_to_72_characters` and exit code 2.
The client neither sends it nor silently truncates it. A shorter query needs
a separate choice. Avoid private text and credentials even in a rejected query.

The existing block supervisor validates each request, binds its budget to the
current offer and run, then records a signed `web.requested` event. Each request
can consume one dedicated descriptor in the sealed controller. Only a typed
query passes to the operator's one-shot reader. There is no inbound listener.
A `web.received` receipt authenticates status and result digest. The actual
untrusted text comes back as native shell output. A receipt is evidence of a
fetch attempt, not of a page's claims. Replay cannot perform a fetch. At most
two calls per Bash block. Use one for slow sites. Timeouts consume reservations.

The paired reader recognizes a canonical arXiv abstract URL such as
`https://arxiv.org/abs/2304.03442`. Only the exact host and abstract path with
a valid month, sequence width and optional version pass the numeric identifier
check. Search terms and query parameters still use the full filter. A match for
the normalized paper number in local private material blocks the read.

The public-read channel waits up to the worker's 15-second ceiling. Neither
the channel nor receipt settlement can extend execution. When the supervisor
confirms teardown and all effects were acknowledged public reads, a timeout
still returns code 124 with empty worker output. The signed terminal action
retains the independent broker observations. The next Monolith input of the
same wake can present them as untrusted `public_observations` if they fit.
It checks the ordered receipt digests and parent references before presentation.
Denials have a status and no body. If any request failed, the timeout message
lists the broker outcomes in request order. Both receipt references survive a
long subsequent local history lookup. A missing receipt never authorizes recovery.
No shell fragment, staged change, new network access or automatic retry is
part of this handoff. See [the timeout tests](../tests/test_public_deadline.py).

No browser profile, cookies, JavaScript, forms, authenticated pages, local addresses,
IP literals, proxy configuration or non-HTTPS ports. All DNS answers are checked
at every hop, direct IPv4 connections are pinned with normal TLS hostname checks.
Up to two redirects. Only bounded HTML, JSON, Markdown and text are read (512 KiB,
up to 12 pages of 2200 characters, eight links). Search sends terms to Bing.
Requests disclose their query or path and public source address to third parties.
The read worker runs with an empty environment apart from the fixed executable path,
locale and time zone, absent private mounts and dropped privileges. No private
text is automatically coupled to the URL. Filters for suspect credentials, long
numbers and excerpts from the draft or messages can miss paraphrases or short
identifiers. These checks do not make arbitrary egress private. Use a trusted
single-user identity and switch off public reads for sensitive work. A failed
read, challenge or empty result provides no evidence of absence.
