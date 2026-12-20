# 持续认知与双后端验收

只验证有真实实现和下列证据的条件。原始 H01 见 [G0–G5、H01-A–G 与 PS-01–28](tracking.md)，本次运行合同见 [操作手册](dual.md)。以下 M0–M7 是迁移门槛，M01–M14 是 v1.1 机制实验，C01–C18 是调度扩展。PASS 仅限所述实验。行为实验单列，模拟外部接口的结果不得解释为真实模型能力。

## 版本与复验

- 固定 H00 `5948e8eb9f56a50a0db58ffb427a06090552fd47`，同树公开根 `1bec519005db0d7c61d1dd8efb9ce545e79df8eb`。迁移起点 `94d2c670024983debfaa21b6bff3812d1bf9accb`。独立分支 `pisces/h01-dual`，保留原 `pisces/h01` 及 N 系列。详见 [M0](../migration/M0.md) 与 [发行指纹](../migration/baseline.json)。
- 两台主机运行原生 `tests/run-all.sh` 的固定提交为 `0c8d0623465e993dd5276026e89de6219fe58f2c`。其后 `6300a37` 提交了隔离回归入口，`c4e1ba06f00c202e26a989ce34d3e8b81e63fe58` 细分观察站工具回执和实际接收量。从 `0c8d062` 到受测发行版 `396d861` 的改动均在扩展目录。用 `git diff 0c8d062 396d861 -- bin thinkers tests` 在仓库根核实。
- [开发机](../migration/native-cloud20.json) Linux 6.18.64，119 个脚本成功，3 个失败，退出 1。[固定 H00](../migration/h00-cloud.json) 也出现相同三项失败。该内核没有 `/proc/thread-self/children`，`test_exec_termination.sh` 与 `test_oversized_argv_records.sh` 在终止后观察到后代仍在写入。另有 `test_thinkers_pending.sh` 观察到 A、C、B。后者在[早期 H01](../migration/h01-cloud.json)曾通过，时序不稳定，未修改原测试或降低断言。
- [Ubuntu 6.8](../migration/native-ubuntu20.json) 122 个脚本全部成功，退出 0。两边都跳过了需要真正 root、sudo 和专用 shellm 账号的内部 UID 检查。原生 `test_run_all_identity_env.sh` 会创建一份内层 `test_fixture.sh`，计数只纳入外层脚本。Ubuntu 用 [regress-image](../tests/regress-image) 重建精确同树浅提交，UID 65534、只读挂载、独立网络和进程空间。参数为已校验的发行 SHA、源码树 SHA 与发行清单 SHA-256，标准输入为该 SHA 的原始 commit 对象，拒绝不一致的内容。不会挂载个人 HOME、网络或服务套接字。未复测 macOS CI。
- [c4e1ba0 发行检查](../migration/checks21.json) 含扫描、LOC、ShellCheck、Bash 3.2 解析、兼容检查、旧实验核验的退出码和输出摘要，另有 23 项控制器、UI 和消息测试。核心 12360 / 12500，未变更宪章和上限。浏览器观察测试用真实 Chromium 与本地合成数据覆盖 320–1280 像素、设备校验、返回前台、手动锁定、匿名拒绝、撤权、原文转义、跨段、流式显示与中断。

以下命令在完整 Git 历史、普通 Linux 用户和私有沙箱中执行。若不能创建命名空间，使用[已验证主机](operations.md)。上游脚本从仓库根运行，其他命令在扩展目录。真实远端模型和 Slack 均不参与这些命令。

```bash
tests/run-all.sh
cd contrib/pisces-h01
umask 077
export PYTHONPATH=tests
export H01_EVIDENCE="$(mktemp -d)"
python3 -B tests/reap.py python3 -B -m unittest discover -v -s tests
python3 -B tests/check_evidence.py
python3 -B tests/check_continuity.py
experiments/check-prompt-study
```

单独复现双向接续、完整渲染和故障路径时可用下列命令。只在新目录写合成数据。省略种子时用系统随机源。固定的仅为分歧材料，线程号、时间、资源读数和延迟会变化。

```bash
export PYTHONPATH=tests
export H01_EVIDENCE="$(mktemp -d)"
export H01_TRANSFER_SEED="$(python3 -B -c 'import json; print(json.load(open("migration/transfer-pair.json"))["seed"])')"
python3 -B tests/reap.py python3 -B -m unittest -v \
  test_transfer_pair test_period_echo test_terra_compat test_transfer \
  test_tool_denial test_period_refusal test_period_review test_period_controls test_clock_boundaries
```

### 如何核对发行版

[受测提交 `396d861`](https://github.com/MutsumiThePhilosopher/Pisces/commit/396d861d8e96ebb0ee42ada78028a73cc2c1e252) 的 Git 树为 `56fdb6740e748529c2d7d1f63400065462c43ea3`。安装清单中的 `tree` 字段记录未改造 H00 的树，不能用它代替受测提交的树。发行清单 SHA-256 为 `a935195e376e91bda5d7676bac669ce0361870aa7dca6918f20a39e97d729f87`。部署目录与单独解包的副本均通过该摘要和文件检查。完整验收请使用 Git 检出，历史兼容测试需要两份旧提交。

[逐条结果](../migration/m23-suite.json)记录本次受控回归、唯一测试名、原始日志摘要和退出码。[发行检查](../migration/checks23.json)保留八项检查、八次早期全量回归的结果与反例、受测路径摘要及实验入口。日期用 UTC。测试入口和单独核验程序均不会自动开启正式服务。以下结果只描述本地机制。

| 提交 | 成功 / 执行 | 秒 | 退出码 | 范围 |
|---|---:|---:|---:|---|
| `0c8d062` | 315 / 315 | 3421.609 | 0 | 已封存拒绝的限定复核 |
| `c4e1ba0` | 315 / 315 | 3348.899 | 0 | 观察站显示工具拒绝与供应商上限 |
| `396d861` | 319 / 319 | 3212.923 | 0 | 时钟、双向交接及以上全部路径 |

早期全量运行 `a75a6e3`、`1b1a5c0`、`a427be3`、`3b3ff2e` 和 `0392aca` 都有失败，各次的具体标识在发行检查的 `earlier` 内。曾观察到联想引用不稳定、版本授权指纹差异、过期提案断言不符、跨步骤投递与随机回执失败。关联对象与普通文本分开校验见 `3b3ff2e`、`d4aa579`，正常消息及数字串拒绝样本见 `ce33967`。修复后的通过不能替代原始失败记录。

`c4e1ba0` 的 `test_period_recovery.Closure` 在模拟授权被撤销时有一条子进程诊断 `replay_mismatch`，记录在 `diagnostics`。该处检查重放摘要与计费镜像是否均相符，故障注入令一次内部登记未到达外部预留。正常关闭路径拒绝确认。测试随后用受限恢复入口核实未提交 1 次，外部预留、发送尝试和计量均为 0，旧副本未改变。子进程的拒绝和测试方法最终的 `ok` 独立记录。核验器不把不可识别输出改写成成功。

在当前交付检出中可执行以下只读核对。可选 `--case` 会列出对应的用例和源码行号，比如 `T08`、`C15`、`M05`、`G02` 或 `D08`。`T` 项只给出离线用例，范围另见 [H01 追踪矩阵](tracking.md)。`G02` 的离线模拟不提高真实实验状态。`D08` 是按原规格未启用的可选分组。

```bash
cd contrib/pisces-h01
python3 -B tests/check_release.py
python3 -B tests/check_release.py --case M05
python3 -B tests/check_release.py --case D08
```

复跑时在独立的临时 `H01_EVIDENCE` 目录保存完整日志。校验覆盖原生 bin、thinkers、tests 以及扩展的入口、控制面、监控、沙箱、核心和测试目录。它比较这些目录的源码和可执行位，核对测试标识、结果、两档交错试验和对照范围。新日志中时间、单次摘要及注入故障时子进程的诊断可能变化。建议使用受支持的 Python 3.12、SQLite JSON、Git、Bash、jq、Bubblewrap 及[沙箱依赖](operations.md)。运行结束须保留原退出状态。

```bash
set -eu
umask 077
export PYTHONPATH=tests
export H01_EVIDENCE="$(mktemp -d)"
rc=0
python3 -B tests/reap.py python3 -B -m unittest discover -v -s tests > "$H01_EVIDENCE/test.log" 2>&1 || rc=$?
tail -n 8 "$H01_EVIDENCE/test.log"
[ "$rc" -eq 0 ] || exit "$rc"
python3 -B tests/check_release.py --compare "$H01_EVIDENCE/test.log"
```

## 各阶段

| 阶段 | 结果 | 实现与证据 | 明确界限 |
|---|---|---|---|
| M0 | PASS | [运行前基线](../migration/M0.md)、[原版扩展](../migration/h01-suite.json)与[五组 Terra 对照](cognition-study.md) | 旧测试的失败、缺项和假设保留 |
| M1 | PASS | `journal`、`threads`、`inbox`、`test_dual_vault`、`test_continuation_state`、`test_period_echo` | 受信根和有界工作集，供应商状态不能替代历史 |
| M2 | PASS | `gateway`、`ledger`、`scheduler`、[实际时间线](../migration/native-continuity.json) | 一槽，允许异步收件和并行工具，未知远端占用不回收 |
| M3 | PASS | `native`、`direct`、`outbound`、[先答后补](../migration/two-stage.json)、[跨段样例](../migration/synthetic-handoff.json) | 真实 dispatcher 与沙箱，合成 Slack 对端 |
| M4 | PARTIAL | [Codex schema](../migration/codex-schema.json)、[隔离策略](../migration/codex-policy.json)、[本地线协议](../migration/codex-wire.json) | 真实授权的高级会话实验 NOT_RUN。仅临时会话可进入正式路径 |
| M5 | PASS | [Flash 真实合成数据](../migration/deepseek-synthetic-5dad65e.json)和 D01–D07 离线故障注入 | 仅已探测的 Flash 工具和文本协议。不推断其他型号、实际算力或账单 |
| M6 | PARTIAL | [双向对照](../migration/transfer-pair.json)、[启用广播](../migration/board-on.json)与[关闭广播](../migration/board-off.json) | 迁移、读测和两个消费者的因果性已验证。长期真实行为及自动路由未验证 |
| M7 | PARTIAL | [交接与交还](../migration/foreground-rehearsal.json)、[停止及故障](../migration/controlled-termination.json)、两机原生回归 | 云开发内核存在原生失败。未强制对实际身份回退、复现损坏或触发未知外发 |

旧链路见 M0。新链路由 `deploy/pisces-continuity` → `sandbox/managed_period.py`、`period_controller.py` → `pisces_h01/continuity/native.py` 激活。实际修改的核心为 `bin/thinkers` 的受管提示和前台 step、`bin/context` 的受控渲染、`bin/recap` 在排队前释放写锁、`bin/shellm` 的工具/终态边界、`thinkers/_lib/common.sh` 及两个 step 的角色和回执接入。保留原版独立启动路径。旧版提示在原模板中保留供关闭模式使用。受管模式改用经摘要核验的模板树。

[连续两次 Terra 请求](../migration/synthetic-terra-inputs.json) 来自真实临时适配器的渲染器。[答复请求及 Flash 后续请求](../migration/synthetic-handoff.json) 保留完整合成输入、两个随机词、已投递证据和文件输出。用合成 HOME 标记替换临时路径。两个样例的接收值均为该测试参数 10000。正式的限制须读具体授权。`test_period_diagnostics` 和 `test_flash_long` 复核另一个 15000 档位。没有真实聊天原文、人员履历、认证内容或供应商推理正文。

## 机制逐项追踪

路径以 [continuity](../pisces_h01/continuity) 和 [tests](../tests) 为准。表中测试简写 `managed_native` 指 `tests/test_managed_native.py`，其余同理。按 ID 搜索方法名即可核对具体断言。标为 PASS 的机制限于相应的本地路径、合成许可及受控模型或传输。交付回执和故障边界由真实模块处理。运行输出见 [m10 全量方法](../migration/m10-suite.json)、[后续控制器](../migration/checks21.json)、[渲染和接续](../migration/checks22.json)及本页列出的专项产物。

| v1.1 | 状态 | 模块 | 实验和观察 |
|---|---|---|---|
| M01 | PASS | threads、journal、native | managed_direct、continuation_state、transfer。原线程跨运行、接入私聊、继续随机分歧，真实下一步写入不同 |
| M02 | PASS | inbox、gateway、cognitiond | dual_gateway、managed_direct。50 条差量到达时能收件和撤销。[原生时间线](../migration/native-continuity.json)记录 52 条输入、计算峰值 1 |
| M03 | PASS | gateway、native、recap | managed_recap、managed_direct、dual_gateway。父请求释放许可，实际摘要、notes 均被计量，发信先于 notes |
| M04 | PASS | actions、inbox、workspace | dual_gateway、managed_native、period_race。关联版本变化拒绝发布，无关输入不抹掉有效结果 |
| M05 | PASS | direct、feedback、outbound、sandbox/period_mail | managed_messages、feedback、slack_changes、period_echo。唯一确认、先答再查、连续补答、主动组、编辑删除、晚到和 NO_REPLY |
| M06 | PASS | stage、actions、sandbox/period_recovery | managed_native、managed_messages、period_recovery、tool_denial。丢回执保留实际文件、停止重做。已证实未发布时才允许更正 |
| M07 | PASS | gateway、ledger、providers/app_rpc | dual_gateway、period_controls、app_session。取消应答和终态分别处理，同一远端结果去重，缺尾继续占槽 |
| M08 | PASS | threads、migration | continuation_state、transfer。竞争 CAS、工作集冻结、版本冲突、试读无效果权。双后端同时在线的真实竞争未测 |
| M09 | PASS | sessions、context、providers/deep_wire | transfer、deep_protocol、period_pair、flash_long。拒绝无权限的派生材料，完整出站正文和档位再次核对 |
| M10 | PASS | sessions、migration、sandbox/continuity_vault | dual_vault、period_vault、image、transfer。保留旧根与 guard，权限变更后不复用原会话。原生会话恢复单列 G02 |
| M11 | PASS | ledger、sandbox/period_span | dispatch_policy、dual_gateway、period_span、period_review。重报、累计差量、撤回、缺尾、未知费用和跨段余额 |
| M12 | PASS | workspace、association | workspace、association。相同观测分别启用和关闭广播，预测时钟及关联线程的可运行状态改变，未选内容不混入 |
| M13 | PASS | native、gateway、tools、sandbox/period_controller | managed_public、terra_compat、period_mail、deep_tools。受管模型出口和单次沙箱的真实执行。外部客户端内部实际有效工具目录仍见 G07 |
| M14 | PASS | cognitiond、scheduler、workspace | cognitiond、managed_messages、workspace。无任务时仍可延续、搁置或休息，重复材料不无限续算。无自然行为结论 |

| 调度 | 状态 | 机制证据与边界 |
|---|---|---|
| C01 | PASS | managed_direct、period_echo。入站和答复进入下次实际请求，文件结果同时依赖两段信息 |
| C02 | PASS | managed_native、managed_direct。长任务结束前另一线程取得模型、收件并提交，峰值仍为一 |
| C03 | PASS | dual_gateway、managed_direct。忙碌时推进输入、期限和控制，不能越过未归还的许可 |
| C04 | PASS | dual_gateway、managed_direct。超过 30 条消息和多次修订，轨迹游标不受旧 16 项队列限制 |
| C05 | PASS | managed_native、period_race、workspace。计算中、终态至执行前、实际发布前分别更正 |
| C06 | PASS | dual_gateway、managed_native。无关并发输入可保留，相关文件变更作废旧效果 |
| C07 | PASS | dual_gateway、app_session、period_controls。取消、终止、晚到及状态不确定分离。高级 GPT 能力单列 |
| C08 | PASS | dispatch_policy。固定种子 719–723，每组 1600 次机会，8 个普通候选，权重 1–4，结算耗时 1–300000 毫秒。高优先连续最多 4 次，间隔界限为 120 个派发机会。超额候选不在保证内 |
| C09 | PASS | workspace。同一广播影响 expectation 和 association，关闭后两项效果消失 |
| C10 | PASS | managed_recap、managed_direct、managed_native。实际摘要与 notes 等待时不占父槽或共用写锁 |
| C11 | PASS | managed_direct、slack_changes、managed_messages。合成时钟跨旧 TTL 302 秒，领取推迟到可提交时。游标写失败与领取前后恢复均核对唯一性 |
| C12 | PASS | continuation_state、managed_native。发布边界退出、重放，已写未确认的工作不重做 |
| C13 | PASS | cognitiond、period_controls、period_span、managed_native。drain、强制停止、按名称停止和授权交接。兼容关闭时保留原生命令 |
| C14 | PASS | terra_compat、period_grant、managed_direct。受信入口绑定角色与上限。实际渲染无单一认知功能条款，单 Bash 块的语法仍在 |
| C15 | PASS | clock_boundaries、dual_gateway、slack_changes。跨三个所有者周期、时钟前跳和回拨、输入修订与迟到证据均走正式逻辑。已到期授权不会重新激活。见[时钟实测](../migration/time-gap.json) |
| C16 | PASS | dispatch_policy、association、workspace。焦点保持与关闭分别产生 aabbaabb 和 abababab，工作集与广播各有独立对照 |
| C17 | PASS | dual_vault、compat_history、image、period_diagnostics。[独立命令实跑](../migration/foreground-rehearsal.json)保持历史，从合成身份切回兼容路径，未重启 |
| C18 | PASS | continuation_state、managed_native、terra_compat。未签名、绑定不符、模拟来源与真实观测分离 |

## 后端专项

| 实验 | 状态 | 证据与限制 |
|---|---|---|
| G01 | PARTIAL | 实际 Codex 0.179.0 schema 与隔离策略已探测，临时 Terra 已有授权记录。高级会话的账户能力和工具目录不完整 |
| G02 | PARTIAL | test_app_session 与 [本机协议实验](../migration/codex-wire.json)显示持久线程回读，远端模型随机分歧恢复未验证 |
| G03 | PARTIAL | 本地回环捕获 4 个请求。随机 steer 在后续请求里出现，不能证明已在同一远端生成内使用 |
| G04 | PARTIAL | app_session 模拟自然终态竞态、丢失确认和避免盲目重发。真实远端 NOT_RUN |
| G05 | PARTIAL | 本机客户端返回 interrupt 应答和终态，丢尾与迟到由受控测试验证。远端实际终止和费用未知 |
| G06 | PARTIAL | app_session 核对 compaction、resume 和权限变更拒绝，真实远端 NOT_RUN |
| G07 | PARTIAL | 回环未见工具名。隔离后的功能列表与 thread 返回标志不完全一致，未能证明有效工具全集，持久会话未放行 |
| D01 | PASS | deep_protocol、deep_tools。真实工具 SSE 和文本非流式，离线分片、Unicode、用量和断流 |
| D02 | PASS | 真实 Flash 三个请求中调用一次授权工具，下一请求使用真实反馈，试验检查随机信息。离线覆核工具 ID 和沙箱拒绝 |
| D03 | PASS | 相同合成材料的无工具三次请求，历史不带供应商专属推理字段 |
| D04 | PASS | 真实工具组还包含无调用的 assistant 消息。历史回传逐条核对，离线缺项拒绝 |
| D05 | PASS | deep_tools、flash_long。模拟残缺 JSON、超限及断流，无未完成工具执行。没有在线人为断流 |
| D06 | PASS | deep_protocol、period_span、period_pair、flash_long。协议段切换、撤权、长流、价格和累计额度校验 |
| D07 | PARTIAL | [实际用量](../migration/deepseek-synthetic-5dad65e.json)能核算缓存、输入、输出和推理子项。effort 仅有请求被接受依据，无法独立量出服务端算力 |
| D08 | NOT_RUN | 可选 Beta 前缀续写未启用，DEFERRED |

### 真实合成数据与尚欠对照

2026-12-20 的[最新独立验收](../migration/deepseek-synthetic.json)使用 `409fe95` 中的合成测试程序。测试指令明确要求把结束赋值写在产生答案的同一个 Bash 块里。两个校验值仍须从隔离工作目录读出，执行、计量和结束判定保持原样。`tests/check_continuity.py` 直接核对本次程序摘要和每次请求的用量。两组共用 41.010 秒，均返回 `local_final`。本项只检验 DeepSeek 工具和文本协议。

| 本次条件 | 请求 | 输入 | 缓存命中 | 输出 | 其中推理 | 峰价估算（元） |
|---|---:|---:|---:|---:|---:|---:|
| 工具与协议继承 | 3 | 10241 | 6912 | 756 | 637 | 0.012984 |
| 无工具 | 3 | 7839 | 4480 | 1891 | 1805 | 0.022027 |

此前两份未通过记录分别在输出截断和提案拒绝时终止。两份记录均保留在控制端，合计 14 次请求，估算 0.148560 元。本轮 6 次请求估算 0.035011 元，三轮共计 0.183571 元。旧测试的成功项未用于补足本轮。以下为保留的历史数据。

[真实 Flash 合成试验](../migration/deepseek-synthetic-5dad65e.json)共用 34.959 秒、6 次提交，身份和消息均为合成。没有取得账单和首字节计时。输入中已含缓存，输出中已含推理，峰价为本地报价估算。

| 条件 | 请求 | 输入 | 缓存命中 | 输出 | 其中推理 | 峰价估算（元） |
|---|---:|---:|---:|---:|---:|---:|
| C1 工具与协议继承 | 3 | 14788 | 9344 | 596 | 474 | 0.016031 |
| C0 无工具 | 3 | 12819 | 7808 | 532 | 448 | 0.014591 |

两组均在收到随机信息后正确使用，分别正常结束。合并峰价 0.030622 元，低谷价估算 0.015312 元。实验时长、单一物料与不同流式协议使结果不足以评估长期质量。旧提示研究、正式授权期间的自然活动和本次真实合成试验都没有被混成新的行为对照。

- A0、A1、B0、B1、B2、C2 在 v1.1 的等预算真实研究均为 NOT_RUN。C0/C1 只完成协议样本。临时 GPT、会话恢复、steer 和中断应在分别授予的隔离条件验证后再比较。B01–B05 长期真实试验仍未执行。
- X1、X2、X3 的真实跨模型研究 NOT_RUN。机制组 `test_transfer` 验证同模型换代与短摘要。新增 `test_transfer_pair` 以同一随机种子建立两份新身份，各 5 个合成请求。分别让两个后端接管同一线程的去程和回程，每次先试读、再执行。完整组两次均写出分歧中的第二个随机值，摘要组两次均写出未解决标记。试读无动作权，原有模型专属材料没有迁移。[摘要和时间](../migration/transfer-pair.json)里的 token 都是模拟值。实测的是信息能否影响工具，不能外推为模型自发选择。
- 尚需在明确授权和固定成本下进行等预算随机交叉、盲评以及时间间隔后的回忆、长期兴趣与自发性研究。没有实现完整 H02–H05、严格非明文 PS-06/08 或神经可塑性 PS-09。

### 同一轮中途收到私聊

[同轮交错实验](../experiments/check-active-pair)只模拟消息对端和模型输出。它使用独立的临时身份，运行受管 Cognition、原生 Monolith、responder、notes、单槽许可、Slack 收件和模拟投递、Flash 工具协议、真实沙箱及轨迹重放。每次从同一份随机生成的二乘二表开始。自主工具先等待 12 秒再读表。只有工具实际进入运行状态后才投递一条模拟私聊，建议查看其中一行。即时答复独立选一列。后续 Flash 请求须看到完整工具反馈、入站消息和已确认的答复，才能从表中选出单元格。模型替身只能将来自工具的受限字母串写入临时文件。

相同种子下分别对调行和列。每种上限跑四个组合，顺序由种子决定。更改其中任何一项，实际文件都改变。两个档位的相同组合写出了相同的值，效果不依赖更高上限。[时间线与结果](../migration/active-pair.json)保留各次请求的角色、接收上限、模拟用量、实际时间戳与文件值的摘要。所有模型输出均为模拟。真实外发、真实模型请求均为零。

从受信收件到模拟投递为 **3634–4899** 毫秒。文件工具完成到同一个自主步骤交给 Flash 的下一请求为 **406–743** 毫秒。统计的是这台机器上实验的最小和最大值，包含本地调度开销。每个模型请求都独占一个时隙，即时回复在工具结束前完成。这里没有将信息写入已经提交的供应商推理，也没有测出生产网络响应速度。该对照能证明两条内容可共同影响动作，不能证明真实模型一定采纳建议。

预跑时子进程和独立验收都返回 0，外层命令使用顶层 `exit 0` 仍被开发环境报告为退出 1。用空的 `exit 0` 复现该差异，改为子 shell 传递退出状态，并在加强时间顺序和角色检查后从头跑完两档。这里只纳入后两次完整且内外退出码均为 0 的记录。

在扩展目录从同一随机材料复验。每条执行命令会创建四个独立 HOME。以下脚本的输入只有合成种子和两个接收上限，可替换种子。核验器本身不执行文件中的指令。

```bash
set -e
umask 077
target="$(mktemp -d)"
seed="$(python3 -B -c 'import json; print(json.load(open("migration/active-pair.json"))["runs"][0]["result"]["seed"])')"
for cap in 4096 15000; do
    python3 -B tests/reap.py experiments/check-active-pair --seed "$seed" --receive "$cap" > "$target/$cap.json"
    experiments/check-active-pair --check "$target/$cap.json"
done
```

## 时钟跳变与授权有效期

`test_clock_boundaries` 的原始复现先将模拟时钟拨过截止时间，观察到过期，再恢复原墙钟。旧的 `Controls.status` 再次返回可用。[前后记录](../migration/time-gap.json)保留了失败。修复后模型许可、记录段与前台时段分别记住首次检测到的到期。调整时钟不能使该授权重新有效。时钟异常发生在两次采样之间且没有被采到时，仍由最初的单调时间上限兜底。

同一个测试文件在三个所有者周期内保留同一线程。时钟先前跳 5200 毫秒，缺失区间覆盖为 unknown。事前预测先以 expired_unobserved 结案，没有 Brier 得分。迟到的窗内受信证据使其改为 verified。修订后的输入进入真实 Monolith，并产生一次可核查的文件写入。之后回拨两小时，历史顺序仍以游标为准，缺口保持未知。时差只在同一启动周期内比较单调读数，不推断离线经历。模拟的是时钟和模型，未改宿主系统时间。

## 一次封存故障的复现

在旧提交 `a427be3bd4af193f7cb71175e28199c38855ceb4` 上用合成提供方请求写受保护名称。真实隔离程序退出 0，暂存区核验拒绝发布，旧桥无法确认工具结果，报告 `unverified_tool` 和 `segment_failed`。[旧版重放](../migration/review-legacy.json)继续报告失败，直接重开被拒，没有额外调用或外发。

[工具修复](../migration/tool-denial.json)和[完整控制器复验](../migration/period-refusal.json)使用真实隔离文件系统。第一项拒绝返回 125，原文件不变且没有发布。下一次模型许可携带受信反馈，合法操作退出 0，观测与写入摘要相同，第三次模型调用正常结束。工具历史数量依次为 0、1、2，重放一致，无未决项。此前已生效、回执缺失或无法证明没有发布的情况仍需复核，不能藉此放行。手动接续条件见 [操作手册](dual.md)。

在开发中出现过随机十六进制回执触发出站数字串保护的测试失败。改用随机字母作为正常消息样本后，另将数字串列为拒绝测试。真实出站规则保持不变。源提交 `ce33967` 与 `test_feedback.Outcomes` 可核查。
