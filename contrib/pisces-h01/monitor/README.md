# Pisces 观测站

仅限本人。这个附加组件在登录后显示最新授权时段，不能唤醒、暂停或续期，也不为模型开放任何接口。安装 H01 或运行测试不会自动开放网站。

## 持续版

已配对授权显式使用 `"initiatives":"unlimited"` 时，私信栏会显示主动分享总次数不限。组间隔至少 5 分钟，投递回执照常记录。

本页适用于当前受控发行版，另见[激活和停止](../docs/dual.md)。界面会区分运行、休息、等待核验、已封存和中断。逐次调用以控制端回执为准，结束前也能看到已登记的活动。摘要、部分发布和完成发布不能混为一谈。最多回看四个已验证的前段，快照超过传输上限会减少可显示的历史。这个限制不删除旧封存。

- 每次显示模型、角色、请求档位、接收上限及已知的用量。总输出包含推理。缺失分项时不能推断为零。Terra 不返回可供这里读取的推理正文。模型完成、工具发布、消息投递分栏核对。工具的 125 回执意味着变更被拒绝，工作区未发布。消息送达和同一条回复在自主请求中出现的次数是不同指标。
- Slack 面板只在当前时段明确获准时显示“总次数不限”。主动分享仍仅限原配对私信，每组至少间隔 5 分钟，每组最多 3 段。各段分别核对投递回执，未确认的内容不重发。答复、补答和主动分享分开统计。总预算和时段截止时间保持有效。
- 普通快照为已授权的 DeepSeek 调用提供索引。网页每次读取均须由原配对设备签名确认。采用原文授权后，流式片段和终态记录原样显示 API 的推理字段，不按关键词、编号、链接或标点修改内容。该字段不代表模型的完整内部状态。仅有推理字段的已计量空答复也可显示，断流或绑定不符的片段不作终态展示。
- 主机的 `sandbox/period_observer.py` 把单次调用的显示副本写入受保护目录。上限为 256 KiB UTF-8 文本和 1 MiB 传输帧，超限会明确说明。旧授权下已遮盖的内容无法还原。原文可能包含敏感信息，请仅用可信设备查看。换设备或撤权会阻断访问，不自动物理擦除已保存副本。原文不写入轨迹、其他模型、通用诊断或实验报告。
- 配对后回到前台自动签名。后台隐藏会取消活动请求并清空显示。用户主动锁屏后，同一标签页保持手动锁定，须点击进入。登录不等于本人持续在场。请在共用或交接设备前手动锁定并撤销访问。

## 本机开发者读取

机主可以单独授权服务器管理员查看这条鱼已保存的 DeepSeek `reasoning_content`。授权默认关闭。启用后没有到期时间，跨运行段和系统重启保留。持有该机 root 权限的维护者均可使用。它不启用网络监听、消息转发、定时采集或模型请求，也不改动网页设备签名、运行许可和预算。

在已校验的发行目录 `contrib/pisces-h01` 中运行 `deploy/pisces-developer-view SLOT` 并选择一个操作。

| 参数 | 结果 |
| --- | --- |
| `--enable` | 按机主明确授权绑定当前身份、根记录与原配对设备 |
| `--status` | 核对授权状态与当前段号 |
| `--list` | 仅列出序号、状态和可用字节数 |
| `--read N` | 通过管道输出第 N 次完整返回的 UTF-8 原文，不加换行 |
| `--partial N` | 只读取仍在生成中的一次快照，流式片段可能不完整 |
| `--disable` | 单独撤销本机开发者权限，保留原始记录和设备显示 |

`--list` 与 `--read` 可添加 `--generation G` 选择同一身份、同一原配对设备下的已封存段。配置位于 `/etc/pisces-developer-view/SLOT.json`，仅存绑定信息。身份变化、设备不符、撤销、旧版已过滤记录、回执或字节数不符时拒绝读取。不会读取 Terra、私信收件箱、密钥文件或原始命令来补全缺失内容。DeepSeek 已返回的字段本身可能含有私人材料、引文或控制字符。请通过受保护的管理连接和可信文本阅读器查看，不执行其中的指令，不将原文写入常规日志。

## 旧版时段与共用界面

- 顶部显示运行进程是否持有时段锁、当前活动类型、活动开始时间、最近预留和剩余时间。数字来自操作者账本。前台在运行期间约每 3 秒刷新，停止后约每 15 秒刷新。展开本段进度可见每次预留时刻、相邻预留间隔和最近的 Slack 查收。间隔可能包括工具执行、私聊或整理工作。预留时间不能说明最后一次流式进展，查收不能证明消息进入了下一次模型请求。中断后已记账但没有可核查产物的调用单列，不重新计量。
- 一轮封存以后，按检查点显示原生行动意向、显式思考笔记、观察、FINAL 和分页回显的有限节选。可以展开上次时段最后一个有时段元数据的自主轮。分页回显是符合约定格式的工具输出，可能来自资料或笔记，不能单凭它证明出处或理解程度。网页节选还须匹配受信实际回执的摘要，每个回执只用一次。页面不会执行这些字符串。过滤先检查未截断的原文，疑似凭据、邮箱和控制字符所在条目整条隐藏。普通链接、UUID 和 64 位十六进制引用替换为标记后再检查。每段最多 15 条节选，优先保留每个类别的近一次记录和本人笔记，避免网页先占满篇幅。遮盖不改动原始轨迹。
- 输出数量包含推理 token。分项缺失用横线显示，单列未计量的活动。逐次用量来自同一原生用量文件的新增区间，按 run ID 分原生和辅助两组，各组与核验证据交叉核算。旧版 Terra 调用的推理 token 没有对应的可读正文。卡片的进展信号和静默时间限于末次请求有该回执时。流式进展可以重置空闲计时，绝对时段不延长。
- Slack 面板分开列出轮中接入、已核对呈现、回复选择和投递。轮中接入是本轮调用的子集，切换到 Slack 筛选会包含对应自主轮。普通快照不提供私聊正文、原始请求、工具命令、推理字段、登录资料或任意本地文件。显式笔记仍可能提到人的情况。过滤只降低误泄露风险，获准浏览器和服务器管理员都必须可信。
- 关闭页面不影响鱼。页面切至后台时清除活动 DOM。超过 30 秒没有新快照会隐藏之前的记录。再次验证会使用保存在此浏览器本地的设备密钥。共用解锁设备的人也能这样做。

## 隔离边界

1. `gateway.conf` 只有 IPv4 HTTPS 443，限制 Host、速率、连接和大小。关闭访问日志、缓存、会话票据和 0-RTT，去除身份和转发头。TLS 私钥由 systemd 凭据目录只给隔离网关。没有明文回退。使用带 IP SAN 的 ECDSA 证书。
2. `web.py` 使用独立的动态用户和两个 Unix 套接字，没有网络或身份目录访问权。公网仅有静态资源、挑战和经设备签名的受保护读取。每次读取要求单一设备的 WebCrypto P-256 签名，绑定主机名和 30 秒、一次性的随机挑战，最多保留 256 项。没有登录 Cookie、查询密钥、跨站许可或请求日志。首次显示公钥指纹不会自动批准。站点私有路由默认没有 Tailscale Serve 映射。该套接字还检查根进程对端、Host 和唯一的 Tailscale 登录归属，公网无法借请求头走这条路。
3. `readout.py` 不读客户端字节，仅向本地 Unix 连接写入有上限的已过滤快照。它只读绑定一个实例和一个锁定发行树，启用私有网络和严格文件系统保护，屏蔽控制凭据。原生历史在无附加组的 UID 65534 子进程中读，要求只读挂载，按轨迹和用量前缀核对所有检查点。网络进程无权直接访问此目录。核验失败时显示缺失，绝不将未经核对的日志交给 HTTP。
4. 新版读取器能识别老的派生授权和新建的独立授权。未通过截止时间、请求、检查点和轮次余量检查时，页面不许诺还有下一轮。查收机会只是估算，执行以控制器为准。页面不会试图读取正在写入的未封存工作区。

### 隔离自主实验观测

如需为已获准的单次合成实验启用 `#autonomy-view`，给 `pisces-eye-data.service` 增加两个只读文件绑定。请把 `RUN` 替换为该实验实际的绝对目录，确保文件已经存在并仅由 root 读写。配置随实验授权管理，可通过移除该 drop-in 并重启读取服务撤回。

```ini
[Service]
BindReadOnlyPaths=RUN/contract.json:/run/eye/autonomy-contract.json
BindReadOnlyPaths=RUN/autonomy.jsonl:/run/eye/autonomy.jsonl
```

设备签名仍适用于该视图。它显示由 Journal 导出的输入呈现、外部收件来源、关切入选和工具结果。已收到但尚未呈现的收件不会计入模型输入。同一外部输入若在不同请求中呈现，可累计多次。关切入选是工作空间事件的计数，不指明关切对象，工具完成也仅表示工具回执。此视图只保留来源和状态，无法重放画面、还原请求正文或确认模型关注了哪段文字。

## 安装与启动

以下流程针对已由本人授权的 Ubuntu 24.04 单用户主机，需要 root、systemd、Tailscale、系统 Python 3.12、`python3-cryptography`、OpenSSL、已经验证的 H01 发行目录和至少一次可核对的时段。`SLOT` 只表示实例短名，`VERSION` 为完整 40 位发布提交。私网地址使用此服务器自己的 Tailscale IPv4。不得复用其他用户的设备。

1. 在主机上创建 root 独占写权限的 `/opt/pisces-eye`。把发行树的本目录代码放入 `editions/版本`，目录 0755、文件 0644、`manage` 0755，`current` 用相对软链接指向它。目录层级必须可信且不能对组或其他用户可写。不要把身份、配置、密钥或工作区复制进站点。
2. 使用已核实发行签名和 SHA-256 的 Ubuntu nginx 包，以 `dpkg-deb -x nginx.deb /opt/pisces-eye/gateway/dist` 单独解包。校验动态依赖。独立安装不改变已有系统 nginx。先检查 80 和 443 无其他监听，确认已批准公网 HTTPS、证书协议及公开证书日志。把独立 Certbot 环境放在 `/opt/pisces-eye/acme/venv`，本次使用 5.12.1。私有配置与日志目录由 root 独占。以下命令需要有效的本人同意，HTTP-01 只在验证期间临时使用 80。

```bash
cd /opt/pisces-eye/acme
umask 077
./venv/bin/certbot certonly --standalone --preferred-challenges http-01 \
  --required-profile shortlived --key-type ecdsa --ip-address "$PUBLIC" \
  --cert-name pisces-ip --config-dir "$PWD/config" --work-dir "$PWD/work" --logs-dir "$PWD/log"
openssl x509 -in config/live/pisces-ip/cert.pem -noout -checkip "$PUBLIC" -dates
openssl verify -CAfile /etc/ssl/certs/ca-certificates.crt \
  -untrusted config/live/pisces-ip/chain.pem config/live/pisces-ip/cert.pem
```

3. 从 `/opt/pisces-eye` 安装两个专用组和五个单元，先验收 Unix 只读快照，再按授权开放 HTTPS。`--prepare` 仅支持首次安装，拒绝覆盖既有配置。所有操作成功返回 0，检查失败非零。`--online` 启用网站开机启动，校验本机 TLS、登录、挑战、匿名拒绝和禁止缓存头。就绪校验失败时停用网关。这个操作不会为 H01 创建服务或定时任务。

```bash
cd /opt/pisces-eye
./current/manage --prepare "$SLOT" "$VERSION" "$PUBLIC" "$TAIL"
./current/manage --check
./current/manage --online
./current/manage --check-https
curl -q -sS -o /dev/null -w '%{http_code}\n' "https://$PUBLIC/api/pulse"
```

4. 用本人手机常用浏览器打开 `https://公网IP/`。证书警告时停止操作。核对本人经已确认的独立通道提供的 32 位十六进制**公钥指纹**。在可信终端运行 `./current/manage --pair`，粘贴这一行后回车。已有绑定时拒绝覆盖。回到原浏览器点击进入。服务器永远不需要浏览器私钥。无痕模式、清空浏览器数据、换设备都会导致原登录不可用。更换时先 `--revoke` 再重新核对并 `--pair`，撤销对后续请求立即生效，不能抹掉已经显示的内容。不要在其他站点或设备复制密钥。

## 维护和回滚

短期 IP 证书只有约六天有效。此交付没有安装自动续签，需在到期前手动检查并在续签窗口运行以下命令。若续签没有发生，检查有效期，切勿关闭浏览器证书校验。systemd 在启动时复制证书，必须重启**网站网关**以读取新证书。

```bash
cd /opt/pisces-eye/acme
umask 077
./venv/bin/certbot renew --standalone --cert-name pisces-ip \
  --config-dir "$PWD/config" --work-dir "$PWD/work" --logs-dir "$PWD/log"
openssl x509 -in config/live/pisces-ip/cert.pem -noout -checkend 86400 -dates &&
  systemctl restart pisces-eye-gateway.service &&
  ../current/manage --check-https
```

变更前保留旧版本目录和当前链接目标。只改网站时，用同一文件系统的新软链接和 `mv -T` 原子切换 `current`，然后 `systemctl try-restart pisces-eye-data.service pisces-eye-web.service`。运行 `--check` 和 `--check-https`。仅当必须切换 H01 读取树时，用 `--update-reader 旧提交 新提交` 验证新发行并更新 data 的只读绑定，失败自动还原该挂载配置。此入口不替换其他单元和 nginx 配置。如果版本不兼容，先停用网站，恢复旧链接与兼容的读取树。不要回滚鱼的检查点。

`./current/manage --offline` 停用 HTTPS、两个套接字和网站进程，保留历史和设备记录。若曾单独启用 Tailscale Serve 映射，另行删除那条映射。重新开放前检查证书和设备。`--revoke` 只处理公网设备。

## 验证

在 `contrib/pisces-h01` 下运行。浏览器测试额外需要 Playwright Python、Chromium 和无外网的用户命名空间，测试程序在有外部网卡时拒绝运行。合成数据通过站点自己的 Unix 服务供给真实 Chromium，不访问生产网站。默认不写截图。

```bash
PYTHONPATH=tests python3 -B -m unittest -v test_monitor
node --check monitor/static/eye.js
unshare -Un --map-current-user python3 -B experiments/check-owner-ui --chromium /usr/bin/chromium
```

若发行版禁止非特权 unshare，可在已获准的 Bubblewrap 环境用普通用户、`--unshare-all` 和只读挂载运行同一入口。不要为此修改系统安全策略。检查结果见[测试和环境](../evidence/observation/checks.json)。在浏览器测试内，运维状态、时间线、正文和截止时段来自合成输入。使用真实网页、浏览器密钥、HTTP 解析和 Unix 服务。公网 IP 的 TLS 和匿名拒绝单独从服务器本机核验，不证明用户已在外部网络登录。
