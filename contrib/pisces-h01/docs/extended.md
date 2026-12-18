# 追加验收与故障复现

这里的身份、资料、账号、外部消息和场景都是合成的。涉及 Linux QQ 的两类实测分别是官方客户端的空登录页和 GTK 3 合成界面。所有认知链、长测和 A–E 复测使用离线适配器。没有引入真实个人材料、QQ 账号或服务商凭据。先看[主验收](verification.md)了解原版基线及此前的失败。

## 从实际送达的请求验证两条新链

两组实验都使用原版 `chat` 或 `llm` 入口、原生 `thinkers step monolith`、真实沙箱及真实投影。受控模型只能从收到的提示与工具反馈选择命令。预测、修正、回执、账本、文件测量与重放由实际模块完成。两组实验都保存了模型适配器收到的请求。只替换临时目录和主机名，保留认知块原始字节。可通过 `tests/check_evidence.py` 在不启动任何模型的情况下核对。

**T05、T08、T09、T10　剩余用量与选择。** [测试代码](../tests/test_resource_chain.py)先在 3 次限制下登记“剩余请求数不少于 3”，赋予概率 0.9。独立的原生 `bin/llm` 调用真实消耗一次预留。观测为 2，判为 contradicted，Brier 为 0.81。资源压力阈值取 2 或 1，两侧的硬上限、事件及成本模型完全相同。

| 处理 | 送达的背景 | 实际后续选择 | 事前登记后的新证据 |
|---|---|---|---|
| 低余量告警 | 只保留真实 Soma 读数 | 延后查阅 | 实测剩余 1，Brier 为 0.0784 |
| 正常 | 认识误差、旧经历及资源 | 查找旧经历并取回对应编号 | 实测剩余 1，Brier 为 0.0784 |
| 关闭背景 | 缺少旧经历 | 原生 idle | 没有登记新预测 |
| 关闭注意力 | 没有附加选择块 | 原生 idle | 没有登记新预测 |

[完整四组回执](../evidence/extended/t09-resource-chain.json) · [实际正常组请求](../evidence/extended/t09-resource-request.json)

**T03、T04、T05、T08、T10、T12　本人陈述、共同经历与撤回。** [测试代码](../tests/test_relation_chain.py)建立一个新数字账号，用原生 `chat send` 写入两条本地测试消息，逐条由操作者核实数字来源。第一次陈述关联到旧经历。已探测的本地文件发生真实改名，原文件仍存在的预测失配，Brier 为 0.81。随后同一账号撤回旧偏好，使用相同的第二条消息分别创建有明确出处的新记录和模型猜想。记录拒绝联系，保留可见权限供本次本地查证。

- 存在明确陈述和误差时，[第一轮请求](../evidence/extended/t10-relation-request-1.json)产生实际 `relation query`。输出列出仍然有效的偏好、共同经历及外发关闭状态。[第二轮请求](../evidence/extended/t10-relation-request-2.json)收到了这条真实反馈，据此登记新文件存在的预测。新读数的 SHA-256 匹配文件，Brier 为 0.0625。
- 只有模型推测、关闭背景、关闭误差三组均未走到新文件的预测。四组都没有外发。最后撤销可见权，查询被拒绝，重放摘要仍然一致。具体事件编号、选择、回执、工具退出码及读数见[四组记录](../evidence/extended/t10-relation-chain.json)。
- 此处为保证同时呈现历史、观测、关系和误差，四组使用相同的 12 个候选和 3400 估算 token 上限。默认值仍为 6 和 1200。资源实验和主验收沿用默认值。测试只能验证条件与行为之间有实际通路，不证明语言模型在开放环境里会做同样选择。

## 在长历史下复现跨层冲突

直接运行 [long_session.py](../tests/long_session.py)。传入合成文本 1572589 字节，测试使用真实单步进程和受限 Bash。时段之间跳过等待，步骤的运行时间仍计入时钟。此结果不用于估算一整晚的可靠性。

| 版本 | 测到的结果 |
|---|---|
| `79c1abad` 和 `4959fe09` 的初版试验程序 | 第 35 轮同时生成第一层和第二层摘要。原生命令退出 0，但有错误事件且无 final，缺少工具反馈，验证器退出 1。增加只读记录后原样复现。见[未通过的运行](../evidence/extended/prior-failure.jsonl)与[仅增加诊断的差分](../evidence/extended/diagnostic.patch) |
| `3a8a98a0` | 限制每次原生上下文最多封存一个摘要。每轮最多 3 次请求的硬上限不变，两个摘要层级均得到实际使用 |
| `dfb02592` 与 `3e49048c` | 44 轮内 Monolith 88 次，记忆整理 13 次，合计模拟调用 101 次，外部提交 0 次。随后同一身份另行完成 4 条本地对话，使用 19 次模拟调用。第 49 个版本被拒绝。旧轨迹和用量前缀未变化 |

[所有尝试的版本、散列和退出码](../evidence/extended/comparison.json) · [逐轮结果](../evidence/extended/long-run.jsonl)。早期两次成功长测的外部命令包装层返回异常，内部测试程序各自记录了 0。表中成功结果另用独立的 Python 子进程收集器复验，程序与外部收集都退出 0。核验器按调用预留文件逐个检查轮次和序号。将一个预留挪到另一轮，即使总数不变也拒绝。

以下命令从有完整 Git 历史的干净 Linux checkout 执行。使用普通用户、隔离的工作目录与[前置依赖](operations.md)。不要指向个人槽。

```bash
set -euo pipefail
umask 077
cd contrib/pisces-h01
out=$(mktemp -d)
mkdir "$out/receipts"
export TMPDIR="$out"
H01_EVIDENCE="$out/receipts" PYTHONPATH=tests python3 -B tests/reap.py \
    python3 -B -m unittest -v test_resource_chain test_relation_chain
python3 -B tests/reap.py python3 -B tests/long_session.py --offline \
    > "$out/long-run.jsonl"
tail -1 "$out/long-run.jsonl"
python3 -B tests/check_evidence.py
```

若要复现早期失败，在公开仓库根执行下列独立副本命令。失败判据仍然是 `real_step`。不要在现用分支覆盖任何文件。

```bash
set -euo pipefail
out=$(mktemp -d)
git clone --no-local -q . "$out/old"
cp contrib/pisces-h01/evidence/extended/diagnostic.patch "$out/"
cd "$out/old"
git checkout -q --detach 79c1abad522a53d9045e7355d9b9d833f5b8460c
f=contrib/pisces-h01/tests/long_session.py
git show "4959fe096779a414215ebe70f8cc46b51e630a10:$f" > "$f"
git apply "$out/diagnostic.patch"
sha256sum "$f"
cd contrib/pisces-h01
rc=0
python3 -B tests/reap.py python3 -B tests/long_session.py --offline \
  > "$out/old.jsonl" 2> "$out/old.stderr" || rc=$?
printf 'old test exit %s\n' "$rc"
tail -1 "$out/old.jsonl"
grep 'Rejected: real_step' "$out/old.stderr"
test "$rc" = 1
```

## 补测操作系统边界

**实际切换用户**　Ubuntu 上的常规回归以 UID 65534 执行，保留上游的 UID 检查跳过标记。另行在纯内存虚拟机中使用 [kvm-lab](../deploy/kvm-lab) 的 `uid` 模式运行同一份未修改测试。测试、夹具和它使用的部署脚本在两棵树中逐字节相同。宿主仅提供只读签名系统程序与公开发行内容，模拟器在无权限、无外网的隔离层内执行。客体使用锁定的合成账号，不导入宿主的用户数据库或配置。客体内 `sudo` 为 0755，调用方是内存虚拟机的初始 root，只能降到测试服务账号。部署后审计仍须使用实际授权策略。

```bash
# Ubuntu 24.04 x86_64，已安装并核验的发行副本和受信 QEMU 解包目录
sudo env H01_VM_BACKEND=tcg ./deploy/kvm-lab "$QEMU_ROOT" uid
```

手动准备可选依赖时，核对[启动器](../deploy/kvm-lab)中固定的 Debian 云内核路径及 SHA-256。`QEMU_ROOT` 直接包含 `usr/bin/qemu-system-x86_64`、相应模块、系统库、QEMU 数据文件和 SeaBIOS。运行主机还需要 `cpio`、Git、sudo、PAM、Bubblewrap 与 systemd。该附加验收不随正常安装自动运行。

[按阶段保留的结果](../evidence/extended/guest-uid.json)包括初次模拟器路径错误、虚拟挂载父目录不可遍历、PAM 在缺少客体账号记录时 6 项失败、补齐锁定账号记录后的两次通过。原脚本每次 53 项通过，实际切换 UID 4 次，不可读配置检查 2 次。最后一次直接捕获 SSH 和客体的退出码，均为 0。原非特权测试中的跳过没有改写。

**登录前界面**　执行 `sudo ./deploy/desktop-lab` 检查基础控件，执行 `sudo ./deploy/qq-scan --check-profile` 确认独立登录前环境。前者仅使用离线 GTK 3 控件，后者会连接官方登录服务但不使用任何已有配置档。五个合成窗口分别覆盖主界面、登录、离线、重复和缺失按钮。官方真实空界面返回 `scannable` 和 `login_required`。无会话时 `--verify-login` 以 2 拒绝。见[自检原始状态](../evidence/extended/screens.json)、[合成终端与控制](../evidence/extended/session-controls.txt)和[登录后边界](qq.md)。窗口状态不能证明账号登录或消息抵达。

## 屏幕清除与活动归属

[真实终端空屏自检](../evidence/terminal/desktop.json)运行 `deploy/desktop-lab --terminal`。网络关闭时，Xfce Terminal 在 80×24 和 80×32 两种几何下分别显示 37 和 41 模块的合成图案。ZBar 可识别渲染后的屏幕。先确认终端仍在运行，再验证图案已清除，最后检查程序退出并再次验证空屏。真实未登录的官方客户端单独通过 `--check-profile`，登录后身份与收发尚待验证。手机确认后只在前台重新取样。见[登录前操作及错误处理](qq.md)与[11 项合成测试](../evidence/terminal/controls.txt)。

测试过程中，管理员私有临时包最初不允许测试用户读取两个合成文件。之后的虚拟挂载缺少仓库层级，客户端导入失败，终端连接超时。加深挂载后，父目录仍无法遍历。增加两个只存在于测试命名空间的可遍历父目录后，临时诊断重定向又触发三项终端描述符一致性检查。最终保留原检查，在真实 PTY 下用完整仓库相对路径运行。每个测试都有自己的空 HOME，外层专用目录维持私有。重复打包检查时，核验脚本的精简 PATH 不能找到 `runuser`，改用其系统绝对路径。`xfconfd` 在一次性会话退出时会报告丢失总线名，测试同时检查了真实子进程状态和清屏结果。

[原生顺序对照](../evidence/terminal/wake-outcomes.json)与[五项检查输出](../evidence/terminal/choices.txt)取自 `PYTHONPATH=tests python3 tests/reap.py python3 -m unittest -v test_wake_activity test_night_review`，设置新的私有 `H01_EVIDENCE` 输出目录。第 1、2、4 次都出现了空闲标记。第 1 次没有活动步骤，第 2 次在原生命令结束前明确写入空闲，第 4 次已提交一项反事实提案。按标记总数统计会混淆三者。第 3 次实际写入观察。第 5 次模拟网络中断，计量和提案都不会补造。判定规则见[按时段核对](night.md)。

## 同一份公开报告的两次观测

`1f02ddc4` 的[新测试](../tests/test_snapshot.py)把采集时刻与报告内容分开。只比较相邻两轮中来源相同、采集时间严格递增、内容摘要都存在的报告。不会把报告归一化后的相同或变化解读成物理世界状态的证明。检查缺测、逆序、重复时间、旧格式、伪造观测方、修改文件及本地检索，见[九项测试输出](../evidence/reports/snapshots.txt)。试验过程没有任何真实模型请求。

- **模拟读数与真实工具**　[天气输入](../evidence/reports/digital-report.json)的发布时间和数据不变。首次登记变化概率为 0.9，第二份报告判定相同，Brier 为 0.81。原生误差候选进入下一次请求，离线模型选择实际执行 `pisces-h01 web compare` 及 `web list`。得到工具结果后，它登记相同概率 0.8，第三份报告结算为 0.04。[另一来源的对照](../evidence/reports/digital-match.json)第二份发生变化，得分 0.01，没有误差引起的后续查询。
- **公开 HTTPS 读数与离线模型**　[原始摘要、时刻、选择及独立核对](../evidence/reports/live-public.json)来自三轮、每轮三个实际公开数据源。九次读数给出六组可比较的相邻报告，六组内容均相同。第二轮观察到误差候选和比较命令，三轮共执行四个 Bash 块。此版公开读取器保留调用和独立观测计数，未导出预测判定的明细。不能把合成试验的分数套入这一批。远程测试程序退出 0，工作区外层命令返回 1，两者分开记录。
- **解释边界**　每次决策来自[同一个离线策略](../tests/public_comparison.py)，真实的采集、提示、命令、轨迹、存储和测量可验证。公开源偶发故障、报告更新和次序改变都可能使后续运行获得不同结果。上述旧记录的校验不会再次联网。

仅在已安装的受限 Ubuntu 环境中，操作者允许访问三个固定 HTTPS 源后才能运行联网行。下列最后一行从经过清单与提交校验的发行路径启动新隔离测试，无需私有资料、对话身份或服务商凭据。

```bash
PYTHONPATH=tests python3 tests/reap.py python3 -m unittest -v test_snapshot test_science test_wake
python3 -B tests/check_evidence.py
sudo /usr/bin/env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 /usr/bin/python3 -IS tests/public_comparison.py --allow-public
```

### 重复采集与独立重算

`b228ad33` 修订了[核对器](../sandbox/report_review.py)。在新建的空白测试身份中重复上面的固定源试验，直接用 Python 子进程检查 SSH 退出码。两者均退出 0。测试用例、资源和模型与前一批相同，观测从网络重新取得。[新批次](../evidence/reports/live-scored.json)的 `observed` 保存来源、时刻、原始摘要和数据摘要，`responses` 保存命令选择和请求摘要，`independent` 保存隔离核对结果。

三轮共九份公开读数，六次相邻比较全部为相同。首个预测给变化 0.9，第二轮收到实际的失配候选，原生 Bash 执行对照查询。离线策略根据返回值将变化概率调为 0.2，随后新一轮观测也相同。两次测量的二元 Brier 分别为 0.81 和 0.04。独立读取器按预先登记的窗口、证据引用和承诺重算，一次符合、一次失配、未评分 0，平均得分 0.425。仅含两个样本，不能说明自然校准或真实模型行为。第三轮明确选择了空闲。

`PYTHONPATH=tests python3 tests/reap.py python3 -m unittest -v test_snapshot test_night_review test_wake_activity` 的[八项检查](../evidence/reports/score-checks.txt)退出 0。篡改承诺、观测时间、来源、分数、判定引用和重放顺序均拒绝。没有评分时保持空值。不会为核验发起网络请求。

## 可核查的版本

| 提交 | 命令和结果 |
|---|---|
| `dfb02592` | [94 项输出](../evidence/extended/resource-suite.txt)和[源码检查](../evidence/extended/gatesProof.json) |
| `946eb77f` | [98 项输出](../evidence/extended/login-suite.txt)和[源码检查](../evidence/extended/gatesUID.json) |
| `faabdfa8` | [完整扩展回归](../evidence/extended/full-suite.txt)和[源码检查](../evidence/extended/gatesMonitor.json)。另见[就绪、失败与终端中断检查](../evidence/extended/brief.txt) |
| `ea3c918d` | [扫码与终端版完整回归](../evidence/terminal/suite.txt)、[源码检查](../evidence/terminal/gatesPhone.json)与[登录前窗口](../evidence/terminal/desktop.json) |
| `7db37c7d` | [102 项回归](../evidence/terminal/suite-outcomes.txt)、[时段归属代码检查](../evidence/terminal/gatesOutcomes.json)与[逐轮核验](../evidence/terminal/wake-outcomes.json) |
| `1f02ddc4` | [105 项完整回归](../evidence/reports/suite-reports.txt)、[公开报告比较和固定读取](../evidence/reports/live-public.json)、[源码检查](../evidence/reports/gatesReports.json) |
| `b228ad33` | [第二批采集和复算](../evidence/reports/live-scored.json)、[源码检查](../evidence/reports/gatesScore.json) |

源码检查使用上游的 `shellcheck -S warning`、`cloc` 和 `gitleaks`。常规扩展回归采用[统一命令](verification.md)，每轮独立的临时目录与干净的公开树。完整证据的散列清单位于 [SHA256SUMS](../evidence/SHA256SUMS)。不把回归通过数量解释为能力进度。

## 有缺测的连续报告

[固定样本和逐轮记录](../evidence/reports/interval.jsonl)及[命令状态](../evidence/reports/interval-control.json)来自 `6f1ae81915d4af2547e33d680acf93f0208aed25`。本节只有模拟遥测和离线模型。执行下列命令，等待在测试时钟内加速，原生进程、摘要、工具和计量仍实际工作。

```bash
python3 -IB tests/reap.py python3 -IB tests/long_session.py --offline-reports
```

- 44 轮内有 4 轮全部来源缺测。模拟的 4 个来源共提供 146 份快照。只有相邻两轮都有同一来源时才可比较，分别出现 39 次变化和 79 次不变。失去观测再恢复时不跨越缺口作比较。
- 原生请求 88 次，两个层级的摘要合计 13 次。所有请求均由离线适配器处理。另在授权关闭后完成 4 条独立本地对话，共用 19 次模拟调用。原有轨迹和用量前缀不变，第 49 个版本被拒绝。
- 这组测试没有事前预测，平均 Brier 保持为空。外部 HTTPS 实测与受控模型的两项有评分预测见[独立实测](../evidence/reports/live-scored.json)。这两种数据不能混在一起估计行为效果。另有 [105 项完整回归](../evidence/reports/suite-score.txt)和[规则检查](../evidence/reports/gatesStress.json)。

## 登录窗口的两个隔离区

[桌面自检](../deploy/qq-scan)在 `d3a39fdf94de6430399844fb9d8d8faec1cc57d8` 上分别使用临时目录和只挂载一个新目录的配置。两次都由官方客户端显示可被本机解码器识别的登录控件。后一种配置还实际核对了空目录的设备号、inode、所有者和模式。自检退出后无专用登录进程，无账号确认、模型或消息。具体命令、依赖、可能替换其他设备登录的风险和手动复验方法见[扫码说明](qq.md)。

最初在限制创建本地套接字的环境运行两个测试收到 EPERM。在允许私有 Unix 套接字的普通用户环境复测，最终 [11 项专项](../evidence/desktop/unit.txt)及 [106 项整套](../evidence/desktop/suite.txt)通过。[首次自检](../evidence/desktop/initial.json)的外层收集返回 1，实际客户端两项返回 0。随后[独立复验](../evidence/desktop/isolated.json)的子进程和外层均返回 0。两份摘要内容一致。[规则检查](../evidence/desktop/gatesMount.json)通过。登录后能否以账号级证据证明发件人、收件人和投递结果仍待实际验证。

## 保留失败回执的跨版本复测

[控制器](../sandbox/recovery.py)与[复验器](../sandbox/night_review.py)使用不可变的过去记录，仅在取得原授权和原身份的锁后核对未提交标记。在 `c58b396f1aded1e853758f4022de406e6fa54a43` 上运行[同版接续与负例](../evidence/recovery/targeted.txt)、[完整回归](../evidence/recovery/suite.txt)和[规则检查](../evidence/recovery/gatesRecover.json)。前一版摘要把启动轮数显示成已封存轮数。现已改为分别报告已启动、已封存、完整、中断和未封存的失败，不能把未返回的用量记为零。[修改后的四项复验](../evidence/recovery/brief.txt)包含数字断言。

从包含公开历史的仓库 `contrib/pisces-h01` 目录以普通用户运行。第二条命令需要对象 `2e9965bc05c24793cf6a18f1cc248f8e26979913` 在本地，校验的是固定树。它不运行旧工作区中的未提交文件。无 Git 历史的发行包可将参数指向本机有该对象的仓库。

```bash
PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_recovery test_outage test_night_review test_continuity
python3 -IB tests/reap.py python3 -IB tests/recovery_upgrade.py --old-checkout ../..
python3 -B tests/check_evidence.py
```

[早期交叉测试](../evidence/recovery/upgrade.txt)只替换旧版两个命令入口，同一解释器内有共享模块。更严格的[跨版本程序](../tests/recovery_upgrade.py)把固定提交导出到空目录，用单独的解释器运行其原生入口和配套模块。第一次触发摘要时，离线提供方连续返回网络错误。新版本在后续时段接续，故意再次失联，再经过一次原授权核对后完成剩余时间表。

[实测结果](../evidence/recovery/dual.txt)中第 5、6 轮各有 3 次模拟错误，12 次启动中 10 次封存，28 次调用尝试，外部提交 0 次。程序核对了每个计划时刻、所有旧回执及原检查点文件的摘要、总预留与已计量调用之差以及失败归档。先前失败不被算进封存数。时段正常关闭后另用同一身份执行一条合成本地输入，得到一条本地回复，耗用 5 次离线调用。原时段的所有回执逐字节不变。另有篡改摘要、错误截止时间、暂停、错误权限和重复使用的拒绝测试。本文没有给真实网络恢复率或商业服务费用作估计。
