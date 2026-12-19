# 官方 QQ 的私有扫码和单一联系人策略

**可核验范围**　[扫码程序](../deploy/qq-scan) 能在新的虚拟桌面打开已核验的 Linux QQ，并向本地操作者显示临时二维码。它不会读取旧会话、注入客户端、调用签名接口、自动操作消息或启动模型。[独立网关代码](../pisces_h01/qq.py) 有离线协议测试。真实账号验证和自动投递未获通过，保持关闭。

## 在已配置的主机上操作

只在自己控制的交互终端操作。使用 SSH 时开启 PTY，关闭会话录制、屏幕共享和不必要的转发。终端使用 UTF-8，建议至少 80 列、32 行。不要通过截图、聊天、普通文件或浏览器转发二维码。

```bash
sudo /opt/pisces-h01/bin/qq-scan --status
sudo /opt/pisces-h01/bin/qq-scan --check-profile
sudo /opt/pisces-h01/bin/qq-scan
# 手机确认后，可随时在这个会话有效期内复查
sudo /opt/pisces-h01/bin/qq-scan --verify-login
```

| 命令或状态 | 含义 |
|---|---|
| `--status` | 检查程序、专用账号、权限、配对政策和独立服务状态。不会启动 QQ。`pinned` 表示策略及客户端通过校验 |
| `--check` | 在抛弃式空目录中检查登录控件和 QR 识别。不向终端输出任何真实 QR |
| `--check-profile` | 在临时文件系统复现正式目录布局，确认专用 UID、挂载、空目录和真实登录控件。复验临时父目录和单个新子目录的挂载，旧会话不可见 |
| 无参数或 `--scan` | 为当前操作创建专用的新客户端目录，生成新码，在前台终端临时显示最多 70 秒。必须用所指定的账号扫码，并在手机上确认。可能替换其他设备的桌面登录 |
| `transition` | 原登录控件消失或失去可见性。只保留已手动启动的官方客户端，最多 12 小时。不能依此推断登录成功。没有后台收件、自动重连或自动发送 |
| `expired` | 到达显示期限。程序清屏并停止本次未确认的客户端。按需重新启动以获取新码 |
| `--verify-login` | 在专用会话中两次检查固定的可见控件。专用程序不可用或服务已关闭时拒绝。不会搜索好友、点击、读取消息或启动新登录 |
| `--stop` | 停止本命令创建的临时服务 `ph01-qq-login.service`，保留私有数据。退出不等于注销账号。原桌面服务不受影响 |

命令执行成功返回 0，输入、终端、权限、校验或启动失败返回 2，二维码超时返回 4。`already_active` 表示本工具已经有独立会话，不会直接挤掉它。先检查手机设备列表和 `--status`。如果确认该窗口已放弃，可用 `--stop` 后重开。若出现 `private_interactive_terminal_required`，应检查 SSH 的 `-t` 和前台终端，禁止把输出交给管道。已扫描但手机没确认时，不得把窗口切换当作成功。

## 同版部署条件

已在 Ubuntu 24.04 x86_64 的 systemd、Linux QQ 3.2.36-55173 上验证空会话。使用 [腾讯官方发行渠道](https://im.qq.com/linuxqq/) 的客户端。按 [程序散列](../deploy/qq-scan) 检查发行版、入口、启动器和 Chromium 的沙箱组件，拒绝来源不明的镜像、改包、插件和禁用沙箱的启动参数。版本升级后由操作者重新核实来源与散列并重新做隔离测试。无需启动已有的图形会话。

1. 需要 `python3-gi`、`gir1.2-gtk-3.0`、`at-spi2-core`、`xauth`、`xvfb`、`xfwm4`、`dbus-x11`、`dbus-run-session`，以及 Ubuntu 签名软件包的 AT-SPI 2.0 typelib 和 ZBar 共享库。可将 `gir1.2-atspi-2.0` 和 `libzbar0t64` 在新的临时目录用 `apt download` 下载，用 `dpkg-deb -x` 分别展开。只把核验后的下列两个文件按原路径复制到 `/opt/pisces-h01/gateway/desktop-deps/`。目录和程序归 root 所有，非管理用户不可写，无须为扫码运行整套第三方网关。
2. 单独建立系统用户和同名组 `ph01-qq`，登录 shell 为 `/usr/sbin/nologin`，无附加组，不可密码登录，HOME 为 `/var/lib/pisces-h01-qq`，专用用户所有且模式 0700。禁止复用真实用户的 HOME。已有同名用户或目录应先核实，不能覆盖。安装经审计的发行版后，由 root 把上面的操作入口链接到该发行版的 `contrib/pisces-h01/deploy/qq-scan`。
3. `/etc/pisces-h01` 是 root 持有的私有目录。首次通过受保护管道或权限 0600 的文件向 `sudo /opt/pisces-h01/bin/qq-scan --pair` 的标准输入提供 JSON。`owner` 和 `peer` 是两个不同的数字字符串，`label` 是本地显示名。只允许一个发件账号和一个联系人。策略独占创建，已有策略不会被覆盖。不要把真实号码或任何登录材料放到命令行、Git、公共报告或模型提示中。
4. 先执行 `--check` 和 `--check-profile`。两者都应返回 `screen=scannable`、`peer_count=1`、`delivery=false` 和 `account_verified=false`。仅当程序确实未连接用户数据时才能把这些自检状态作为公开证据。

| 相对目录 `usr/lib/x86_64-linux-gnu/` 下的文件 | 核验的 SHA-256 |
|---|---|
| `girepository-1.0/Atspi-2.0.typelib` | `e0577f7eb3ce969032661d201eed028de5944dbab35ed2f8a799342a2fa3aa36` |
| `libzbar.so.0.3.0` | `921bb949f3e8745ada79aaa0056a055ef51b003e3b230e1a37bc082e58b9c175` |

[界面代码](../pisces_h01/desktop_login.py) 仅在新登录窗中定位扫码提示和唯一图像控件。显示期间只检查原控件的可见状态。切换后交给下述状态检查。[几何代码](../pisces_h01/qr.py) 在内存中定位并复检可扫描性，不把登录链接解出供程序使用。真实终端前台、相同的三个终端描述符、临时 Unix 套接字的对方 UID/GID 和 systemd 单元必须匹配。默认不开放 TCP 端口。测试只用合成矩阵检查终端输出与清屏，真实窗口自检只报告状态。

### 每次扫码只挂入一个空目录

正式扫码在 `/var/lib/pisces-h01-qq-sessions` 下独占创建一个新目录。外层属于 root，权限 0700。里面的单个新目录属于 `ph01-qq`，权限 0700。服务将原 HOME 的父级视图覆盖为临时文件系统，仅把本次子目录读写挂入。旧版在 `/var/lib/pisces-h01-qq` 下创建的资料保持原样，当前进程无法看到。不要将整个旧目录、存档目录或其他账号的 HOME 放入 `ReadWritePaths`。桌面客户端、模型和 SSH 终端不共享 HOME。

`--check-profile` 使用 `/run` 下的临时空目录和同样的单目录挂载。两种路径都在启动官方应用前核对设备号、inode、所有者、模式及空目录，要求可见父目录恰好只有一个子目录，权限和挂载不匹配即退出。成功返回 `profile_scope=single_fresh_bind`。独立的 `--check` 在一次性 `/tmp` 中运行，返回 `profile_scope=temporary`。自检后没有保留客户端进程。扫码和两个自检互斥。存在进行中的视图、专用服务或残留的控制目录时拒绝并行启动。状态、停止和登录后复查不等待扫码锁。

正式登录的资料属于操作者。停止后仍然保留，新的扫码不自动复用，也不重新登录。未完成扫码也可能留下缓存，需由操作者管理磁盘和保留期限。升级或回滚前请先确认没有正在扫码或使用中的临时会话。

## 不用登录码就能复测终端

配置了上述依赖和 `xfce4-terminal` 的 Ubuntu 主机可以执行 `sudo ./deploy/desktop-lab --terminal`。它在断网的空白 Xvfb 中打开两次实际终端，向扫码程序的终端接收函数交付无链接的合成参考图案，用 ZBar 验证画面可识别，并在终端仍打开时确认画面已清除。没有真实登录或文字消息。普通回归另用 PTY 检查取消和错误。终端使用等宽字体，若手机无法识别，先检查终端列数、行距、颜色与缩放。

可在装有 `libqrencode.so.4` 的普通用户环境执行 `/usr/bin/python3 -IB tests/terminal_screen.py --generate-synthetic | cmp tests/terminal-patterns.txt -` 复核两组[合成图案](../tests/terminal-patterns.txt)。[测试程序](../tests/terminal_screen.py)内有唯一固定的校准文本，不接受任意输入。部署时无需安装生成库。

## 手机确认后读哪些字段

二维码消失，终端收到 `transition` 后会在前台等待手机确认，每次检查间隔 2 秒，最长 45 秒内发起最后一次查询，已在执行的只读查询可能稍后返回。检测到主界面、离线或程序退出时提前结束。窗口和进程必须始终一致，任何异常都不签发消息权限。若当时手机还没有确认，请完成手机操作后执行 `--verify-login`。不必重新扫码。复查不会把屏幕内容送给模型。

| 字段 | 说明 |
|---|---|
| `surface=login_required` | 仍能看到登录控件。空会话自检应该返回此值 |
| `mobile_confirmation` / `transition` | 看见手机确认提示或两次采样不一致。等窗口稳定后再复查 |
| `signed_in_surface` | 同一受控客户端进程出现三项主界面导航。仅证明可见界面 |
| `offline_notice` / `client_exited` / `unverified_surface` | 离线提示、已退出或控件不足以判定。保持关闭 |
| `owner_indicator` / `peer_profile_indicator` | 可独立定位的数字栏可见时，在本机比较整段号码。仅报告 `matches`、`different`、`not_visible`、`not_checked`。可见资料卡未必属于当前会话。两者同时匹配也不签发外发权限 |

[窗口状态](../pisces_h01/desktop_status.py)只在同一个手动打开的临时单元内应答固定的只读查询。使用仅限专用用户的运行目录、Unix 套接字和双向进程凭据检查，拒绝身份变化或长度错误的请求。两次读数必须一致，名单、消息列表、编辑器和输入框不作为号码来源。仅核对候选资料控件和固定导航，用每次独立的随机挑战生成摘要，不在查询链路上传递号码原文。摘要不充当平台证明。

[公开的 Linux 辅助功能实践](https://github.com/Theflowyears/MoonbridgeQQ) 提供判断导航角色和甄别资料卡的参考。未安装此第三方网关。真实 QQ 的已登录界面、数字栏、掉线和手机提示均需在真实登录后复验。缺少可访问控件时保持未知。已跑的 [GTK 3 与官方空界面记录](../evidence/extended/screens.json) 只验证检测机制及登录前的可用性。各次核验均不读取旧客户端或触发外发。

## 为什么扫码之后还有验证

扫码工具不能从登录窗口可靠确认登录的数字账号、目标数字账号或外发权限。原版桌面的托盘、昵称、好友备注和同名文本都不足以作凭据。因此扫码工具没有自动投递路径，也不能把个人阅读槽直接变成无人审批的聊天桥。

如操作者另有合规的独立 OneBot v11 兼容网关，遵守 [操作指南的通信边界](operations.md)。[协议测试](../tests/test_qq.py) 覆盖 TLS 固定证书、登录账号、签名、最近的唯一好友私信、回执、限频和撤销。外部操作必须先预留，未知结果不得重试。没有匹配服务时通过安全拒绝保持关闭。

可选的第三方客户端可能依赖单独的签名服务。以 [上游公开的接入说明](https://github.com/LagrangeDev/SignApiGuide) 为准。接受上游签名服务并不提供服务端授权。涉及个人账户、密钥登记或向第三方沟通的步骤须由相应账户所有者处理。程序不注册外部账号、不导出桌面登录资料、不切换其他来源的签名端点。平台的官方机器人身份也不能冒充已指定的普通 QQ 账号。

测试证据见 [终端和隔离回归](../tests/test_qr.py)、[空配置档检查](../evidence/night/login.json) 和 [完整失败记录](verification.md)。撤回此功能时先停止专用服务，再移除操作者入口。保留现有客户端、私有配对、登录数据和先前身份。

### Already running dedicated client

With the operator's permission, `deploy/qq-current --status` checks only the
dedicated pisces-qq.service. Use `--show` from the operator's own foreground
TTY (at least 47 columns by 24 rows). It will not launch, quit, replace, or log
out a client. Do not redirect, forward or record that terminal. A locked-down
operator policy is required, as for qq-scan. Only use the designated phone.
An expired official QR can be refreshed in place. `--check` reports geometry
only. `--refresh-check` additionally permits a single expired-code refresh.
The original login form must remember exactly the pinned account before a
scan area is sampled. The screen is cleared on transition, timeout, or
interruption. Exit 4 means timeout, 2 means a failed check. Neither a
remembered account nor a disappearing QR proves who signed in. No message is
read or sent by these commands. This is an explicit exception for one
dedicated, non-shared desktop, not a fallback in the relay.

### Optional local console handoff

`deploy/qq-console --check` requires Ubuntu 24.04 x86-64, an idle VT7, the
verified current account form, a 1024×768 framebuffer, and a single private
operator with exclusive access to the machine console. It checks a read-only
RFB greeting inside a fresh loopback-only network namespace. It does not
switch displays, request a framebuffer or read any credential. The QQ
window must match the unit's owner, PID and geometry. This check is
insufficient to certify the cloud provider's mobile VNC experience.

Only the operator should run `--show` from their own foreground terminal.
It switches the machine console to VT7. Use the cloud provider's authenticated
graphical console to interact directly with the stock QQ window. Never enter
a password in the web terminal or this chat. Do not use on a shared or
recorded console. If a verification popup or the keyboard is unavailable,
close the viewer. Ctrl+Q, interruption or the 240-second limit returns to
the previous VT. No request to log in, send an SMS, accept an agreement or
send chat text is made by this program. A closed viewer proves no login.
The viewer can only be used on an exclusive, trusted host. No listener is
bound in the host network namespace. No signed-in display is persisted.

Dependencies in the operator-managed directory
`/opt/pisces-h01/gateway/console-display-v1` are extracted, root-owned
Ubuntu packages verified against the signed index, without setuid/setgid
bits. Use x11vnc 0.9.16-10, libvncclient1 and libvncserver1 0.9.14+dfsg-1ubuntu0.2,
directvnc 0.7.8-1build2 and libdirectfb-1.7-7t64 1.7.7-11.1ubuntu2.
The two program SHA-256 pins are in the command. If any checks fail, keep
the authenticated route closed. The ordinary QQ desktop is not restarted.
