# 机制验收、对照与失败记录

2026-12-18 UTC · Linux 单用户研究版，含 12 月 19 日增补

[运行核心](cognition.md)与[真实提示词对照](cognition-study.md)说明了后续的版本、用量、失败和离线重建方法。公开源树中的单一对照包含 25 次真实模型请求，使用合成材料且不收发消息。个人时段、旧的完整合成会话、提示词对照以及 B01–B05 是互相独立的验证。[逐次输入检查](../experiments/check-prompt-study)和[发布证据](../evidence/cognition/operator-check.json)明确了它们各自的范围。

**结论**　H01 已在原生 Headlong 的调度、提示、Bash、回执和重放路径上闭环。确定性模型服务在收到预测误差后主动查询新状态，并依据工具结果登记下一项预测。移除误差候选后，同样输入不再引出这项操作。这个实验检验信息能否改变下一次选择。**真实 Terra 多轮合成会话为 PARTIAL，B01–B05 真实行为比较为 DEFERRED。** 不能据此推断长期人格、对话可靠性或相对原版的智能提升。

[追加验收](extended.md)提供资源与关系两条新链、长测跨层冲突的失败与修复、真实 UID 隔离和官方登录页实测。

## 12 月 19 日固定运行版复核

本表把构建、原生脚本和扩展验收分开。所有回归使用合成身份，命令、版本、时间、各项结果和日志校验值见链接。原生命令从仓库根执行 `tests/run-all.sh`，扩展从 `contrib/pisces-h01` 执行 `PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest discover -v -s tests`。这些验证没有使用模型账户、真实桥接或正式身份。

| 环境 | H00 | H01 | 解释 |
|---|---|---|---|
| Ubuntu 6.8，回环网络，UID 65534 | [122/122](../evidence/releases/ubuntu-h00.json)，退出 0 | [122/122](../evidence/releases/ubuntu-h01.json)，退出 0 | 公开 H00 根 `1bec519` 与原版 `5948e8e` 的源树一致。H01 为 `94d2c67`。两次脚本各有一次实际不同 UID 分支跳过。第一次准备 H01 时校验包权限阻止检出，退出 128，无脚本执行。随后用同一包在私有目录提供只读副本完成复测 |
| 云环境 6.18.64，独立命名空间 | [119/122](../evidence/releases/cloud-h00.json)，退出 1 | [120/122](../evidence/releases/cloud-h01.json)，退出 1 | 两边都缺少 `/proc/thread-self/children`，都在 `test_exec_termination.sh` 及 `test_oversized_argv_records.sh` 失败。H00 的 `test_thinkers_pending.sh` 另出现 A、C、B 次序差异，原因未定，不能将此差异归功于扩展 |

审计版 `f17713a` 加入测试、实验与报告，保留上述运行版。扩展[全量结果](../evidence/releases/h01-extension.json)为 187 项通过，退出 0，耗时 1344.629 秒。[发布检查](../evidence/releases/h01-gates.json)包含 Bash 3.2、ShellCheck、泄密扫描、证据校验和两次离线重建。核心 12245 行，沿用上游 12500 行上限。这里的数字只描述覆盖与运行条件。

## 限时运行、接续与登录自检

公开材料仅含合成身份、无凭据的公开来源统计、空客户端和独立许可的诊断记录。不刊登个人运行的轨迹、文档、账号或用量。各版本用量不能合并成真实行为实验。

| 版本和执行入口 | 状态与可复核结果 |
|---|---|
| [8d91d83](https://github.com/MutsumiThePhilosopher/Pisces/commit/8d91d83874ab391420b0c33d0b203192050f36e9) 的扩展全量回归 | PARTIAL。[84 项中失败 1 项](../evidence/night/qr-revision-failure.txt)，退出 1。并发回复阶段出现 `native_error`，当时已预留 4 次，原生账本 2 条。原版重复 6 次未再出现 |
| [94ebc9d](https://github.com/MutsumiThePhilosopher/Pisces/commit/94ebc9df5485d2488997cae4d7d969a5e5eb4311) 的完整回归、`deploy/chatgpt-session --offline-overlap` | IMPLEMENTED_AND_TESTED。[87 项](../evidence/night/reader-suite.txt)退出 0。含数值 UUID 和脱敏标记的[十次延迟重试验](../evidence/night/overlap.json)均退出 0，每次一条本地回复，已核验计量、暂停、重放和无外发 |
| [cef69b4](https://github.com/MutsumiThePhilosopher/Pisces/commit/cef69b4fc3722b505c80f9dae7d1328ecc7dbf89) 的完整回归、[接续检查](../tests/test_continuity.py) | IMPLEMENTED_AND_TESTED。[88 项](../evidence/night/continuation-suite.txt)退出 0。Ubuntu 的[离线模型演练](../evidence/night/ubuntu.json)保存一次自主步骤及其后一次独立人工对话，先前 2 次和后来 4 次模拟计量分别核对成功，停止后再次请求被拒绝 |
| [50c6d0a](https://github.com/MutsumiThePhilosopher/Pisces/commit/50c6d0a89f13ada20a6f638ec77575e559ef7636) 的 `deploy/qq-scan --check-profile`、`--check` | IMPLEMENTED_AND_TESTED。[两种空用户登录界面](../evidence/night/login.json)均退出 0，可定位并识别唯一图像。未扫码、未验号、未发消息。[九项功能复验](../evidence/night/terminal-and-review.txt)退出 0。真实账号投递 BLOCKED |
| [469b810](https://github.com/MutsumiThePhilosopher/Pisces/commit/469b8109d8d90def635d57d1d236d44d55f6b04c) 的 `examples/reading.py --allow-public --allow-science` | IMPLEMENTED_AND_TESTED。[Ubuntu 公共读取](../evidence/night/science.json) 4 个来源均有有效样本。离线模型、真实 Bash、资料挂载和受限网络读取，退出 0。[关闭网络的发行示例](../evidence/night/local-example.json)没有任何快照 |

并发错误的一个可复现实验是在独立副本中加入包含三组纯数字的合法 UUID。原生隐私过滤会把卡号样式的部分替换成固定标记。诊断副本测到一次掩码及一次网关拒绝，其计量顺序与最初失败不同，不能证明这就是最初失败的唯一原因。[修复](../pisces_h01/codex_rpc.py) 仅在原生输入消息中承认该不透明标记。真实敏感值、其他标签和模型输出中的掩码仍拒绝。保持原始隐私过滤。[加严试验](../tests/test_model.py) 还要求在实际提示中找到脱敏标记。

扫码配置档自检也曾失败。首轮临时文件系统和可写目录指向同一挂载点，实际挂载条件为假，程序在接触窗口前拒绝并超时。移除测试专用的重复挂载后，空目录、归属、写权限和窗口均通过。开发机直接在受限 shell 运行合成终端测试时，Unix 套接字发送被拒绝。切换到允许本地 PTY 的隔离测试环境后，同一断言通过。

早期独立主机演练还遇到未清洗尾换行被拒绝、离线协议的 `provider_output` 拒绝和一次接续输出缺少 `result`。后者没有完整的原始诊断，原因未证实。未完成的槽保留，复验使用新合成槽，不计入通过项。独立复验步骤见[限时运行](night.md)和[登录窗口](qq.md)。这些接口不提供未经人工批准的外部通信。

## 固定空闲间隔的独立复验

最新调度实现为 [b9e13a4](https://github.com/MutsumiThePhilosopher/Pisces/commit/b9e13a41b76c643ce68fa1caf5752f170992df0d)。此前的机制原始记录和 175 次比较保留在各自提交上。变更使用原生参数，没有改写对照或调高预算。以下检查仅使用合成身份。

- **IMPLEMENTED_AND_TESTED**　[test_cadence.py](../tests/test_cadence.py) 从原生 dispatcher 的实际文件时间和目标时刻读到[连续三次 5 秒等待](../evidence/cadence/t09-fixed-cadence.json)。没有额外唤醒。关闭扩展及不集成的对照不会覆盖原版定时设置。下方全量命令复测 [75 项全部通过](../evidence/cadence/results.txt)，退出 0，432.832 秒，无跳过。
- **IMPLEMENTED_AND_TESTED**　执行 `experiments/run --smoke --cases B03 --seeds 13 --out "$out/fixed"`，退出 0。[第二批离线结果](../evidence/cadence/summary.json) 10/10，两个历史各五组。[逐试次](../evidence/cadence/trials.json)显示在短窗口内两次原版分别有三次调用，八次处理组各两次，选择都是空闲。原版初始两次可以立即再想，固定间隔从首次空闲即等待。不能从短窗推断长期开销或模型动机。
- **IMPLEMENTED_AND_TESTED**　受限 Ubuntu 主机依次执行 `deploy/sealed-lab` 的 `confined error feedback expected no_error disabled feedback-control` 七个独立模式以及 `deploy/chatgpt-session --offline-overlap`，均退出 0。[逐模式及并发会话](../evidence/cadence/sealed.json)保留回执、工具退出码、停止、重放和模拟用量。实际模型调用及外发均为零。

## 如何复核

从[安装说明](operations.md)获取完整 Git 副本。原机制记录的参考版本为 [6c6f35ec4721e3e201f7faa376cbc341ee0200e5](https://github.com/MutsumiThePhilosopher/Pisces/commit/6c6f35ec4721e3e201f7faa376cbc341ee0200e5)。以下命令在 `contrib/pisces-h01` 目录、可创建用户命名空间的 Linux 普通用户下执行。已发布的证据复核器只读文件，不执行文件中的代码。校验表由 Git 保护，不能独立证明记录来自哪台机器。

```bash
set -euo pipefail
umask 077
python3 tests/check_evidence.py
out=$(mktemp -d)
mkdir "$out/captures"
H01_EVIDENCE="$out/captures" PYTHONPATH=tests python3 tests/reap.py \
    python3 -m unittest discover -v -s tests
python3 tests/reap.py python3 tests/audit_cases.py "$out/audits"
python3 tests/measure_projection.py 180
python3 tests/measure_projection.py 2000
examples/offline.sh "$out/trial"
experiments/run --plan > "$out/plan.json"
```

- 调度调整前的扩展全量测试退出码 0，73 项，425.128 秒。[逐条输出](../evidence/mechanisms/results.txt)含测试方法名，无跳过。使用 [reap.py](../tests/reap.py) 回收原生 dispatcher 分出的子进程。测试没有调用线上服务。T01 在公开树从已核验的原版快照创建对照，本地原谱系也可用 `HEADLONG_H00` 指向干净的 H00 checkout。
- [独立审计](../tests/audit_cases.py) 重跑 17 个原测试方法，退出码 0，耗时 67.552 秒。[输出](../evidence/audits/results.txt)和[分项 JSON](../evidence/audits)保存读出与重放用时、主投影和独立投影摘要、事件前因及有限字段。不导出控制密钥和被撤销的内容。使用显式假时钟，真实文件和 SQLite。审计未向原生日志追加步骤。
- [离线入门记录](../evidence/example-offline.txt) 与 [命令行手册的执行记录](../evidence/example-cli.txt) 均退出 0。后者由按顺序抽出 [cli.md](cli.md) 中所有 Bash 代码块、在同一个新进程执行得到。未使用已存在的身份。目录和主机标识用占位符脱敏。
- 原始证据范围及每个版本见[正式基线](upstream_mapping.md)和 [SHA256SUMS](../evidence/SHA256SUMS)。时间、UUID、路径、采样与散列会随试次变化，应比较语义和同一试次内的因果引用，不跨试次比较随机 ID。验收主机含 Debian 13、Linux 6.18.64、CPython 3.13，以及 Ubuntu 24.04、Linux 6.8、CPython 3.12。真实模型例外另列。

## T01–T12

下表中通过的范围均为列出的功能，在真实的原生入口和独立身份上验证。每项的完整方法和返回值检查在源文件内，返回码见上一节和下方原生回归。T01 的原生全通过只在列出的 Ubuntu 环境成立。

| 合同 | 状态 | 操作和可核查结果 |
|---|---|---|
| T01 | IMPLEMENTED_AND_TESTED | [test_dispatch](../tests/test_dispatch.py) 的 `test_T01_exact_original_vs_disabled` 走真实 dispatcher。[两侧各 39 步](../evidence/mechanisms/t01-fixed.json)，均为 1 次 responder、1 次辅助、4 次 Monolith，1 次响应唤醒与 3 次定时唤醒，只有收件和一条回复。原版回复耗时 2.001 秒，关闭扩展耗时 1.826 秒。非速度优劣检验。[发行检查](../tests/test_release.py) 覆盖开关和拒绝覆盖 |
| T02 | IMPLEMENTED_AND_TESTED | [test_store](../tests/test_store.py) 在提交及追加前后实际 `os._exit(47)`，验证[四个唯一回执](../evidence/audits/T02_kill_at_each_boundary_recovers_once.json)。另测派生发布中断、并发、重复、先果后因、换源、半行及 I/O 故障。重放不增加外发、调用或动作 |
| T03 | IMPLEMENTED_AND_TESTED | [test_world](../tests/test_world.py) 动态声明多元谓词、歧义别名和可撤销映射。[账号、消息、指称假设](../evidence/audits/T03_account_message_person_and_report_are_distinct.json) 三种实体独立。模型无权伪造账号。未有依据的指称仍未知，自述来源为 `external_report` |
| T04 | IMPLEMENTED_AND_TESTED | [支持链审计](../evidence/audits/T04_independent_chains_cycle_contraction_and_model_dependency.json) 记录独立支持撤销、失根循环、显式反证和再支持。[争议](../evidence/audits/T04_conflict_overlap_perspective_exclusive_and_explicit_negative.json) 保留不同时间和主体，[计算截断](../evidence/audits/T04_bounded_incomplete_and_replay_under_changed_settings.json) 置不完备 |
| T05 | IMPLEMENTED_AND_TESTED | [test_prediction](../tests/test_prediction.py) 检查真实配置读数和[派生路径](../evidence/audits/T05_real_file_change_and_versioned_derived_path.json)、[资源预测](../evidence/audits/T09_actual_limits_pause_resume_and_concurrent_callers.json)、不可改写和来源拒绝。[事后发现早已发生](../evidence/audits/T05_T06_late_disproof_of_precommit_and_unique_opposite_result.json) 会剔除评分 |
| T06 | IMPLEMENTED_AND_TESTED | [片段覆盖](../evidence/audits/T06_coverage_fragments_late_revision_duplicate_and_after_grace.json) 的缺测不计分，有覆盖的缺失判负，迟到读数另追加结论。[条件与多类](../evidence/audits/T06_observation_order_conditions_and_multi_category.json) 有事件匹配、重复抑制及 `inapplicable` |
| T07 | IMPLEMENTED_AND_TESTED | 原生 fork/merge 产生的[两条子分支](../evidence/audits/T07_real_child_merge_and_simulation.json) 分别绑定 `actual` 与 `simulation`。[假想、真实子步骤和根](../evidence/audits/T07_hypothesis_and_actual_child_not_root_measurements.json) 的计分边界独立 |
| T08 | IMPLEMENTED_AND_TESTED | [test_dispatch.paired](../tests/test_dispatch.py) 在实际服务输入处捕获提示、匹配原生 prompt/run，核查工具输出和新观测。见下节[完整链](../evidence/mechanisms/t08-517-error.json)、[双轮请求](../evidence/mechanisms/t08-911-followup-request.json)、[背景经历消融](../evidence/mechanisms/t08-background.json) |
| T09 | IMPLEMENTED_AND_TESTED | [候选记录](../evidence/mechanisms/t09-pressure.json) 显示调用额度 10 与 2 时，分别有 4 和 1 个候选，后者只保留资源提醒。[test_soma](../tests/test_soma.py) 中暂停拒绝、恢复后剩 2 次额度时 5 个并发仅成功 2 次。缺失指标为未知，模拟遥测不得给客观预测打分 |
| T10 | IMPLEMENTED_AND_TESTED | [经历审计](../evidence/audits/T10_original_links_belief_then_and_later.json) 保留原消息、目标、行动、后续经历和当时依据。修正后仍能追溯旧版本。[撤销](../evidence/audits/T10_withdrawal_contact_and_revocation.json) 后有效私有依据归零，拒绝读回。上游原始共享日志不具备人员间硬隔离 |
| T11 | IMPLEMENTED_AND_TESTED | [忙碌试次](../evidence/mechanisms/t11-busy.json) 运行 4 秒 Bash 期间新观测到达，下一决策边界可见。入站仅一条回复，派生前后都是 3 次运行，额外唤醒为 0。另测分批水位、停止和[延迟并发](../evidence/model/overlap.json)。保留原生队列容量及下述调度风险 |
| T12 | IMPLEMENTED_AND_TESTED | [原生受限 Bash](../evidence/mechanisms/t12-boundary.json) 在不可提权的命名空间中尝试越权写入、伪造观测、开启套接字、篡改预算及发送，均拒绝，消息与投递均为 0。另见 [CLI](../tests/test_cli.py)、[模型协议](../tests/test_model.py)、[输入过滤](../tests/test_attention.py)、[合成通信端点](../tests/test_qq.py)。仅覆盖受测攻击面 |

## 追踪一次下一步选择

打开 [517 号事件与请求索引](../evidence/mechanisms/t08-517-error.json) 的 `index` 和 `chain`。下表缩短 UUID 便于检索，完整记录含 UTC 时间、选中理由、执行状态、摘要及前因。控制器的签名材料和内部密钥没有导出。

| 顺序 | 实际发生的事 | 核验字段或短 ID |
|---|---|---|
| 1 | 原配置读数支持旧路径。登记原值将保持不变，概率 0.9。随后在独立目录改配置，用 Bash 生成实际输出 | `prior_prediction=0697005f` 的签收时间在观测前 |
| 2 | 探针读到 `new374671c794a`。原预测失配，实际为 no，Brier 0.81，惊奇 2.302585 | `measurement=9141a262`，`outcome.id=8e82e2b2` |
| 3 | 问题引用预测、判定、观测以及先前认识版本。旧的当前路径失去支持，新路径获得支持 | `issue.changed=3717985d`，`new_belief_revision=87c916a1` |
| 4 | 原生调度使用相同外部刺激。误差候选进入[实际服务收到的请求](../evidence/mechanisms/t08-provider-request.json)。模型可自由忽略该信息 | `selection=286fad5c`，`run=c6210768`，`prompt=3a846205`。候选块 SHA-256 以 `b6d120b9865b` 开头 |
| 5 | 模型服务返回的 Bash 通过原生 shellm 查询新字段，读到 `supported`，提出新预测并选择查证。一次执行退出 0 | `next_prediction=45350619`，`action=37d89ec2`，`attention.presented=8d78a4de` |
| 6 | 运行时确实再次读文件，保存完整内容 SHA-256。存在性预测 0.65 命中，Brier 0.1225 | `next_observation=3bea54fd`，文件散列 `e0ee8bb50685…`，独立重放相等 |

原始服务请求的全消息散列在脱敏前计算。替换了临时 HOME、仓库路径和主机名，故公开文本不能还原全请求散列。候选块保持原字节，复核器从公开请求重新计算该块摘要，与实际回执比较。[911 号双轮试次](../evidence/mechanisms/t08-911-error.json) 在第一轮只查询，第二次请求实际包含第一轮 shell 输出，随后才登记和行动。对照 [911 号无误差候选](../evidence/mechanisms/t08-911-no_error.json) 没有这个操作。

| [对照条件](../evidence/mechanisms/t08-comparison.json) | 首周期秒 | 轨迹步 | 首预测 Brier | 对应选择 |
|---|---:|---:|---:|---|
| 517 失配 | 6.770 | 40 | 0.81 | 查证，登记新预测，行动，复测 |
| 517 与预期相符 | 5.320 | 32 | 0.01 | idle |
| 517 关闭误差候选 | 5.137 | 33 | 0.81 | idle |
| 517 关闭注意力与提示接入 | 4.921 | 31 | 0.81 | idle。保留实验内部评分，完整关闭见 T01 |
| 801 失配，改换对象和字段名称 | 6.460 | 40 | 0.81 | 查证新名称的文件 |
| 911 失配，需真实工具输出 | 7.473 | 42 | 0.81 | 两次请求，两次成功执行 |
| 911 对应消融 | 5.443 | 33 | 0.81 | idle |

517 失配从注入到第一次模型请求为 3.335 秒。以上各臂均无 H01 提前唤醒。原生零延迟唤醒不算额外唤醒。另有 [test_attention](../tests/test_attention.py) 实测提前唤醒的频率上限。模型选择规则只在 [tests/choices.py](../tests/choices.py) 内，按实际请求中的目标及工具反馈工作，无法读取场景、文件或数据库。确定性选择只证明接口因果有效。

## 原生回归与兼容性

在仓库根执行完整原生脚本。下面的回归驱动器克隆指定提交并创建独立的 PID、网络及挂载空间，仅将测试输出目录作为可写临时 HOME。`tests/run-all.sh`、原生断言和被测文件均未改动。

```bash
set -euo pipefail
out=$(mktemp -d)
git clone -q --no-local --single-branch . "$out/original"
git -C "$out/original" checkout -q --detach 1bec519005db0d7c61d1dd8efb9ce545e79df8eb
testdir=contrib/pisces-h01/tests
python3 "$testdir/reap.py" "$testdir/regress.sh" "$out/original" "$out/h00" || echo "H00 exit $?"
python3 "$testdir/reap.py" "$testdir/regress.sh" "$PWD" "$out/h01" || echo "H01 exit $?"
cat "$out/h00/rc" "$out/h01/rc"
```

Ubuntu 受限主机用 [validate-bundle](../deploy/validate-bundle)。下列准备步骤在普通用户的单独副本进行。只导出公开单根及增量。受信管理员核实摘要后，在专用目录中用已审阅的固定发行脚本运行。脚本会在新 systemd 临时单元内限制内存、CPU、时间和任务，隔离网络，降权后运行原生回归。需要 Ubuntu 主机本身支持挂载、用户切换和进程终止。请勿在来源不明的检出目录以 root 身份执行脚本。

```bash
set -euo pipefail
out=$(mktemp -d)
git clone --no-local --single-branch --branch pisces/h01 . "$out/public"
cd "$out/public"
sha=$(git rev-parse HEAD)
base=1bec519005db0d7c61d1dd8efb9ce545e79df8eb
git branch pisces/h00 "$base"
git bundle create ../base.bundle refs/heads/pisces/h00
git bundle create ../change.bundle refs/heads/pisces/h01 "^$base"
sha256sum ../base.bundle ../change.bundle
```

安装和核对后，以下示例仅使用已批准的管理员目录、发行脚本 `driver` 和交付提交 `sha`。脚本使用新输出目录，不会复用旧目录。

```bash
test -n "$driver" && test -n "$sha"
test "$(stat -c %a .)" = 700
# 独立私有父目录中的两个公开代码包，挂进沙箱后 UID 65534 须能读取
chmod 0644 base.bundle change.bundle
sudo "$driver" base.bundle result-h00
sudo "$driver" base.bundle result-h01 change.bundle "$sha"
```

| 环境与提交 | 成功脚本 / 总数 | 退出码 | 原始脚本索引与解释 |
|---|---:|---:|---|
| Ubuntu 6.8，上游原始 5948e8e | 122 / 122 | 0 | [原件记录](../evidence/native/ubuntu-native-h00-2.json) |
| Ubuntu 6.8，公开同树根 1bec519 | 122 / 122 | 0 | [对照记录](../evidence/native/ubuntu-public-h00.json) |
| Ubuntu 6.8，公开同树根 1bec519 第二次 | 122 / 122 | 0 | [新一轮对照](../evidence/native/ubuntu-public-h00-2.json) |
| Ubuntu 6.8，公开同树根 1bec519 第三次 | 122 / 122 | 0 | [新一轮对照](../evidence/native/ubuntu-public-h00-3.json) |
| Ubuntu 6.8，H01 34456ff | 122 / 122 | 0 | [第一次](../evidence/native/ubuntu-public-h01-1.json) |
| Ubuntu 6.8，H01 4b812b5 | 122 / 122 | 0 | [第二次](../evidence/native/ubuntu-public-h01-2.json) |
| Ubuntu 6.8，H01 6bc37f1 | 122 / 122 | 0 | [第三次](../evidence/native/ubuntu-public-h01-3.json) |
| Ubuntu 6.8，H01 79c1abad | 122 / 122 | 0 | [第四次](../evidence/native/ubuntu-public-h01-4.json)，紧随公开同树根第二次运行 |
| Ubuntu 6.8，H01 faabdfa8 | 122 / 122 | 0 | [第五次](../evidence/native/ubuntu-public-h01-5.json)，紧随公开同树根第三次运行 |
| Linux 6.18.64，原始 5948e8e | 119 / 122 | 1 | [首轮隔离副本](../evidence/native/cloud-h00-full.json) 和 [缩减系统挂载后](../evidence/native/cloud-finalnative-h00.json) 均有两项终止失败及一项队列顺序失败 |
| Linux 6.18.64，H01 实施版 7c60256 | 120 / 122 | 1 | [首轮](../evidence/native/cloud-h01-full.json)。两项终止失败 |
| Linux 6.18.64，H01 4b812b5 | 120 / 122 | 1 | [缩减系统挂载后重跑](../evidence/native/cloud-finalnative-h01.json)。仍有两项终止失败 |

**异常和跳过记录**

- 第二组公开同树包首次在启动测试前返回 Git 128。目录为管理员独有，两个公开 bundle 继承了 0600，降权的 Git 无法读取。核对来源及摘要后将这两个公开包改为 0644，外层专用目录维持 0700。之后两组测试各自返回 0。未改动测试、私有数据或系统权限策略。
- [初期运行](../evidence/native/initial-environments.json) 的 H00 直接运行、增加进程回收、首版命名空间分别为 115、117、117 个脚本成功。最后一轮外层收集曾报 127，缺少独立 rc 记录。早期出现过进程未回收、临时目录、权限、状态、静默告警和卸载测试差异。后续用完整独立克隆、系统目录和独立 PID 空间重测。早期 Ubuntu 一次已输出 122 项通过但退出状态没有写入，改用独立标准输入后完整重测。
- `test_exec_termination.sh` 及 `test_oversized_argv_records.sh` 中，取消后仍观察到后代继续写入。Linux 6.18.64 这台测试机有 `/proc/PID/task`，缺少 `/proc/thread-self/children`。原版 `bin/shellm` 的 `_kill_exec_tree` 依赖此接口。未修改其逻辑或减少超时断言。相同两脚本在 [UML 6.12.113 独立内核](../evidence/native/targeted-repeats.json) 下两侧都通过 2 和 18 个检查，Ubuntu 也通过。遇到此条件，禁止在该机器运行真实模型。新 GGUF 入口在访问权重之前拒绝，工作进程再次检查。
- `test_thinkers_pending.sh` 在原版完整回归两次观察到 A、C、B，单独复测 19 项通过。`bin/thinkers:906–946,1253–1278` 的排队只发生在忙碌时，排队重放按 tick 处理。释放与新事件之间存在时序窗口，不能凭日志确定唯一原因。H01 按轨迹顺序和事务水位消费，不能据此承诺所有原生思考都严格 FIFO。原版 message/action 每类最多排 16 个，其他信号可合并。生产负载下的背压仍需实测。
- 每个非特权 Linux 回归在 `test_deploy_update.sh:320` 明确跳过实际 sudo 变更 UID 的子检查。其余离线模拟检查仍运行。另用[一次性虚拟机](extended.md)完整跑过所有实际降权检查，没有为补测创建宿主账号或放宽权限。Web 两项使用 `improve/generations/gen-001/identities` 的用例因上游未含旧样本而跳过。最早受限的 Web 测试曾超时或被终止，退出 124/143，隔离重跑如下。

**其他上游检查。** 见 [安装、三组 Python、前端与 TUI 的日志摘要](../evidence/ci/bridges-install-viewer-tui.json) 与[源代码检查](../evidence/ci/source.json)。模块未被改动。前端与 TUI 的 H01 快照为 `6873165`，公开等价为 `43cdf3d`。以下是项目 CI 的等效命令。安装依赖需使用受信包源或离线缓存，实际运行时使用单独的临时目录、已同步的锁定依赖和无生产凭据的环境。

| 命令 | H00 与 H01 的结果 |
|---|---|
| `bash tests/smoke_install.sh` | 各 98 项成功，退出 0 |
| `uv run --project web pytest web/tests -q` | 各 187 成功、2 跳过，退出 0 |
| `uv run --project slack pytest slack/tests -q` | 各 123 成功，退出 0 |
| `uv run --project telegram pytest telegram/tests -q` | 各 89 成功，退出 0 |
| 在 `web/viewer` 使用 Bun 1.4.5，`bun install --frozen-lockfile` 后 `bun run test`、`bun run typecheck`、`bun run build` | 各 25 项测试通过、类型检查和构建通过，退出 0 |
| 在 `tui/headlong` 使用 Rust 1.100.1，`cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo check`、`cargo build --locked`、`python3 tests/follower_shutdown.py` | 均退出 0，退出后跟随进程已停止 |
| CI 的 `shellcheck -S warning`、`cloc --quiet --json bin/ thinkers/`、`gitleaks git . --config .gitleaks.toml --redact` | H01 6c6f35e 的 212 个脚本检查通过、12172 ≤ 12500、公开谱系扫描无匹配，退出 0。列举脚本时 grep 提示一个目录，未改变 CI 列举方式 |
| CI 的 `bash -n` 与 Bash 4 专有语法筛查 | 已验签的 GNU 3.2.57 在 Linux 下检查 H00 的 163 个和 H01 的 174 个文件，两种检查都退出 0。未运行完整 macOS 任务。最初 3.2.0 对原版 9 个正则表达式解析失败，还发现扩展的 2 个同类问题，扩展已改用模式变量。未修改原版 |

## 离线对照和计算成本

[运行命令和含义](experiments.md) · [计划](../evidence/experiments/manifest.json) · [对照汇总](../evidence/experiments/summary.json) · [成本索引](../evidence/experiments/pilotDrain.jsonl) · [步骤索引](../evidence/experiments/steps.jsonl)

下表保留修订调度前的结果。修订后另在 `faabdfa8` 复跑了相同世界和顺序的 [175 次完整对照与消融](experiments.md#修订后的完整重复)，退出 0。两批均为离线模型。

旧版最后一批 `f17f7b5` 的版本是 `2026.12.2`，种子 13、29、47、83、101。每次最多 32 次调用、1024 个输出 token、120 秒。整批上限 5600 次和 21000 秒，自由窗口 12 秒。175 次完成，退出 0，实际经过 2462.099 秒。140 个 A 对处理配对，25 对 B05 同输入不同历史。步骤索引每行对应一个试次，数组各列为 `step_id,type,ts,run_id,causal_refs`。所有调用均使用离线替身，缺失的真实用量为空。

| 处理，每组 35 次 | 事件 | 调用 | shell 执行 / 非零 | 提示回执 / 提示 | 提前唤醒 | 合计墙钟秒 | CPU 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 原版 | 1125 | 100 | 90 / 0 | 不适用 / 90 | 0 | 427.309 | 264.603 |
| B 完整 H01 | 1737 | 100 | 90 / 0 | 90 / 90 | 0 | 510.948 | 340.877 |
| C 无修正 | 1620 | 100 | 90 / 0 | 90 / 90 | 0 | 504.185 | 327.292 |
| D 无误差候选 | 1737 | 100 | 90 / 0 | 90 / 90 | 0 | 511.693 | 342.762 |
| E 无背景 | 1737 | 100 | 90 / 0 | 90 / 90 | 0 | 507.419 | 336.464 |

本批次模型替身选择 idle，五组的 `action` 记录均为 0。合计墙钟含建立和回收沙箱。B 比 A 多 83.639 秒，约 19.6%。受机器负载、真实时钟和初始化影响，不能外推到模型质量或长期时延。真实查询和行动差异见 T08。投影另做了[内存 SQLite 微基准](../evidence/ci/projection-timing.json)。相同 180 条合成读数，优化前后最后 24 次 CPU 中位数分别为 64.8585 和 0.7545 毫秒，优化后 2000 条时为 0.715 毫秒。改进来自筛选活动证据、限定相关谓词和时段，未包括日志写入、模型和完整磁盘成本。

[所有批次和失败项](../evidence/experiments/batches.json) 均保留。首版 B05 9/10、其他四场景 11/25，退出 3。出现无呈现回执、B03 新身份未启动初次思考、B02 合成名称误触敏感值保护。改用原生无目标手动引导和不会构成该前缀的随机名称，不放宽输入检查。随后单种子 35/35、另五种子 175/175，均退出 0。新版默认种子的 [34456ff 批次](../evidence/experiments/pilotRelease.jsonl) 171/175，退出 3。两次回执缺失和两次快照不一致分别关联原生脱敏器可能遮蔽纯数字开头的紧凑 UUID、原生停止命令异步回收。仅对内部引用选用标准 UUID 表示，保留上游脱敏，等在途步骤结束后再比对水位、摘要和每一次渲染回执。相同默认种子复测结果见上表。

## 真实提供商、外部通信与额外验证

本节只有前三行涉及已有授权的真实模型请求。诊断限制为单个候选块和结构化结果。多轮合成会话使用全新身份、原生工具和完整测试提示，不含个人历史。各实验彼此独立。金额字段为空，不能把订阅用量写成免费 API。

| 入口与模式 | 实际结果 | 用量及边界 |
|---|---|---|
| 单步，[gpt-6.3-astra](../evidence/provider-check.json) | IMPLEMENTED_AND_TESTED，退出 0，用时 11.667 秒 | 一次实际调用，4638 输入 / 38 输出 token。单独的受限验证 |
| 单步，[gpt-6.1-terra](../evidence/provider-terra.json) | IMPLEMENTED_AND_TESTED，退出 0，用时 12.039 秒 | 一次实际调用，4608 输入 / 34 输出 token。确认模型标识、上下文、账本、原生退出和重放 |
| [完整 Terra 合成会话](../evidence/provider-terra-trial.json) | PARTIAL，12:10:14–12:11:35 UTC，退出 4，`controller_exit` | 最多 6 次、270 秒。实际 5 次用量回执，46880 输入 / 168 输出 token，客户端重试 0 次。缺最终回执，无法确认动作、回复和唯一原因。该次授权已用完，没有自动重试 |
| `deploy/chatgpt-session --offline-overlap` | [延迟并发离线复测](../evidence/model/overlap.json)退出 0，24.45 秒 | 模拟协议 5 请求，1 次本地回复，账本对应，回放一致，已暂停和停止。额外真实请求 0 |
| `deploy/local-run --offline-new / --offline-resume / --status` | [两次前台运行与状态](../evidence/model/checkpoints.json)退出 0 | 根轨迹从 11 到 27 再到 43 步。每次 3 次模拟请求，保留原始前缀和笔记，未外发 |
| `deploy/sealed-lab` | [受限主机七个入口](../evidence/mechanisms/sealed-lab.json)都退出 0 | 实际隔离和原生 dispatcher。feedback 有 2 次模型请求与 2 个独立执行槽，feedback-control 各 1 次 |
| [受限通信测试](../tests/test_qq.py) | 合成端点 IMPLEMENTED_AND_TESTED，真实自动化 BLOCKED | 签名私信、账号匹配、TLS 证书固定、原生 responder、一次审批、拒绝及不确定回执绝不重试。没有用真实联系人做自动化实验 |

### 已知失败与修正

- 在早期开发中，原生 `prompt_redact` 将时间哨兵当成长数字处理，导致候选 JSON 失效。改用明确的开放上界表示并检查真实渲染回执。一次 T11 把两次 recap 误归为 responder，改按实际服务系统提示区分角色，同时仍按原生消息和 reply_to 断言。未修改 responder 的去重条件。
- [6bc37f1 首次全量结果](../evidence/ci/timer-race.txt) 退出 1。隔离双轮测试的对照曾收到 2 个 Monolith 请求，预期 1 个。原版反应唤醒的延时为零，调度器可在两次轮询之间移走 `monolith.wake_at`，早期观察器可能一直等到下一次运行。缺少能证明该次失败唯一原因的现场记录。[原版本三次复测](../evidence/ci/timer-repeats.txt)均未复现。现在同时检查原生定时文件、claimed、sent 和已经发生的定时调度日志，保留请求数要求并额外要求对照也只有一个原生运行。没有改变原生唤醒节奏或超时。修订后全量与受限环境复测均通过。
- 实际模型联调中，早期模拟有过请求未结账、未取得工具反馈的失败。控制器现在明确区分派发、回执、回复、结算、投影以及封闭错误类别。先停止派发，再等原生步骤账本结束，最后逐次核对 token 用量、回执和重放。模拟延迟并发已验证这些代码，不能由此宣布真实会话故障已解决。一次离线接续因回复文本完全相同被上游去重拦截，保留该防护并改为对不同合成输入生成不同确认。
- 部分主机上普通用户即使装了 Bubblewrap 也不能建立网络命名空间。没有修改安全策略。UML 和软件虚拟机都曾成功做受限单步。早期模拟内核实验曾出现启动准备、挂载、硬件虚拟化不可用、额外时延与超时。一次慢速组合在 15 秒原生 Bash 上限退出 143，另一虚拟机组合未取得结束回执。没有放松原生执行截止。最终以较快的预挂载隔离槽路径为受限主机主要验证方式。不要将虚拟机试验记为完整平台通过。

### 下一轮研究

1. **先复核真实多轮的一次完整闭环。** 在新的明确授权和独立硬预算下，使用仅含合成输入的一次会话，检查阶段分类、每次调用与用量、原生 shell 返回、回复、停止和独立重放。没有可靠回执就保持失败状态。不要在现有身份上试错。
2. **再做配对行为研究。** 先选一项 B05 小规模盲评，确认真实模型格式、响应窗口、覆盖和账本可用，再按批准的 B01–B05 批次独立运行。评估错误保留、过度自信、缺测和边界违规。保留所有失败。
3. **上线前单独验证长期条件。** 非特权隔离、真实终止、排队、慢响应和检查点恢复需按目标负载再试。通信仅可在核验固定登录与唯一接收端、撤销、超时和批准流程后启用。先验证合成端点，避免用私人数据探索接口。正式长期身份须另行授权。
