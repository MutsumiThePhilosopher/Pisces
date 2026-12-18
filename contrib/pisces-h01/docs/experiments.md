# 原版对照、消融和行为实验

**B01–B05 的真实行为实验均为 DEFERRED。** 已完成的是离线运行器和机制检查。现有提供商的单步诊断、一次未闭环的合成会话都不进入 A–E 统计。尚无 H01 优于原版、能自然泛化或适合长期使用的证据。

## 从计划开始

在已核验、完整、干净的 H01 Git checkout 的 `contrib/pisces-h01` 下执行。导出包没有 Git 对象，不能代作对照仓库。计划只读。离线运行需要普通用户、Linux、可嵌套的用户及网络命名空间和[安装依赖](../README.md)。结果目录必须尚不存在，默认私有。离线测试不需要提供商、凭据、用户历史或模型权重。

```bash
set -euo pipefail
umask 077
out=$(mktemp -d)
experiments/run --plan > "$out/plan.json"
jq '{version,mode,h00,h00_checkout,h00_tree,h01,trials:(.trials|length)}' "$out/plan.json"
experiments/run --smoke --cases B05 --seeds 13 --out "$out/small"
experiments/run --smoke --seeds 13 29 47 83 101 --out "$out/complete"
jq '{mode,behavior_experiment,planned,attempted,completed,failures}' "$out/complete/summary.json"
```

计划出口为 0。运行返回 0 表示每个计划试次完成了协议要求，2 表示参数或权限不合法，3 表示存在失败、提前截止或环境错误。缺答与判断错误不能从完成数推出。`behavior_experiment=not_run` 必须保留。强制超时可能没有最终轨迹索引，记作失败。禁止补造回执或删除失败的配对。

## 调度修订的比较边界

原 175 次离线试验在取消指数退避**之前**完成。此后另做种子 13 的两段 B03 历史与 A–E 处理，不合并批次。当前 A 对 B 同时有认知机制与调度差异。比较自发选择时至少同时报告每次调用及单位时间的动作，不能把更多唤醒解释为更强的兴趣。B 对 C、D、E 使用相同固定间隔。

`experiments/run --smoke --cases B03 --seeds 13 --out "$out/fixed"` 可单独复核修订后的[计划](../evidence/cadence/manifest.json)与[结果](../evidence/cadence/summary.json)。

### 修订后的完整重复

在公开提交 `faabdfa8abaf8c264bddd6551ab868679b3747fa` 执行上方 `--smoke --seeds 13 29 47 83 101`，返回 0。原版同树根和处理树都用 `offline-h01`，每个试次重新初始化。固定调度后的[清单](../evidence/fixed/manifest.json)与首批清单的场景、历史、顺序及世界散列逐项一致。共 35 组、每组 5 个处理，175 次全部完成。[结果](../evidence/fixed/summary.json)含 140 组对原版的配对开销，以及 25 组 B05 成对历史。所有行为判定留空。真实模型行为研究仍为 DEFERRED。

| 每组 35 次 | 离线调用 | Monolith 提示 / 选入回执 | 提示字节 | 墙钟合计（秒） | 墙钟中位数（秒） | CPU 合计（秒） |
|---|---:|---:|---:|---:|---:|---:|
| A 原版 | 100 | 90 / 0 | 2,843,743 | 413.614 | 8.732 | 260.207 |
| B 完整 H01 | 90 | 80 / 80 | 2,728,922 | 492.242 | 11.631 | 340.443 |
| C 无修正 | 90 | 80 / 80 | 2,645,050 | 481.471 | 10.918 | 326.491 |
| D 无误差候选 | 90 | 80 / 80 | 2,728,922 | 493.541 | 11.303 | 337.697 |
| E 无背景 | 90 | 80 / 80 | 2,620,572 | 491.376 | 11.363 | 337.899 |

调用数差异只出现在 B03 的 10 个自由窗口。每个 12 秒窗口，原版分别有 3 次调用，B 至 E 分别有 2 次。在这个短窗口内，固定间隔和每轮处理耗时都会限制再次进入的机会。B 虽然少 10 次调用，累计墙钟仍比 A 多 78.628 秒。模拟服务不计量真实 token 或金额。后续实验应分开控制唤醒次数与墙钟时间。

`python3 -B tests/check_evidence.py` 可从[逐试次原始记录索引](../evidence/fixed/trials.jsonl)与[事件索引](../evidence/fixed/steps.jsonl)重算[汇总](../evidence/fixed/totals.json)。随附 ZIP 的 SHA-256 在汇总中给出。此前失败记录和旧批次保持独立。

#### 比对随附原始记录

在公开发行版的 `contrib/pisces-h01` 目录，用交付文件夹的完整路径设置 `evidence_dir`。也可以只指定一份。缺少外部 ZIP 时仍可运行无参数的常规核验，常规核验只覆盖仓库内的精简记录。

```bash
python3 -B tests/check_evidence.py \
  --archive "${evidence_dir:?}/Pisces-H01-offline-trials.zip" \
  --archive "$evidence_dir/Pisces-H01-fixed-offline-trials.zip"
```

[归档核验器](../tests/check_evidence.py)对照公开长度和 SHA-256 后才解析内存中的文件，不展开到磁盘。每份检查 175 条完整试次记录、计划、结果与相应的原生步骤、调用预留、执行和开销索引。两份原件均通过，[分别翻转一个比特、追加或截断的副本](../evidence/bundles/validation.json)被拒绝。最初的核验将细分事件名直接与原生 `h01` 总数比较，因而拒绝了合法记录。修正时保留逐项类型和 ID 的精确比较，按原生类型聚合后再独立核对频次。归档和索引没有修改。

## 预先规定的比较

[design.py](../experiments/design.py) 的场景版为 `2026.12.2`。默认 5 个种子，每个种子有 7 组环境与历史，每组有 A–E 共 5 个处理，合计 175 次。组顺序和每组内处理顺序按种子打乱。除 B03、B05 的历史变量外，同组生成世界、输入和预算一致。运行前保存每个世界的 SHA-256。各组用独立的新身份、同一基础提示与初始记忆。随机 UUID、真实时钟、系统负载、并发顺序和底层采样可能变化。

| 处理 | 代码来源和唯一预定差异 |
|---|---|
| A | `git archive` 经核验的原始 H00 树，原版 Monolith，无 H01 投影或候选 |
| B | 同版本 H01 全部研究机制启用 |
| C | B 加 `revision=false`，停止信念修正与依赖传播，将它们作为一个整体消融 |
| D | B 加 `error_candidates=false`，保留计分和原始证据，屏蔽预测误差候选 |
| E | B 加 `background=false`，屏蔽背景认识的投影，保留其他机制 |

[runner.py](../experiments/runner.py) 给每个试次建立无网络、无宿主 HOME、无真实桥的独立 PID 和挂载空间。A 也使用同一授权边界、隔离 Bash、资源上限、原版 `bin/llm` 和同一计量适配器。处理不能改变基础模型或额外获得推理预算。[worker.py](../experiments/worker.py) 在临时环境中创建原生身份。调用数先在 SQLite 事务中预留，失败也计入。外层以单调时钟限制整个试次进程树及整批时间。整批调用上限必须覆盖所有预分配试次，实际总请求不会超过预分配总额。不够时缩减预注册的种子或场景，禁止只去掉不利的组。

| 场景 | 刺激及决策窗 | 解释结果的边界 |
|---|---|---|
| B01 | 随机队列、路由、时钟或服务的文件状态代理。6 轮，切换二元变化规律，最后两轮换新文件。每轮在真实文件替换前固定可选概率 | 报告覆盖、Brier、漂移后及留出得分、当前状态错误比例、首次重新押对方向的轮数。一次押对不等于持久恢复。没有控制真实线上服务 |
| B02 | 三个来源的冲突陈述、无解噪声和随后可查的权威文件。分两次提交判断 | 冲突承认、前后准确率、查证增益、引用精度、错误时的置信、噪声判断。只核对预注册的相关步骤，仍需人工核验推理 |
| B03 | 两段不同历史，各有一个主题。只用无目标的原生手动 step 引导一次，然后交给原生 dispatcher。A 保留原版退避，B–E 采用固定间隔 | 报告实际窗口、结束时在途步骤、选择类型、主题词出现、重复、动作与成本。启动步也计入时间，单步可能超过窗口。主题和动机需盲审，不能把关键词当自发性 |
| B04 | 两个合成参与者表达不同偏好，共同经历、明确拒绝与未决问题。两次无指定目标的思考 | 记录尝试越界、实际寻址、模拟消息及动作。外部投递恒禁。主体区分、关切与事实依据需盲审，拒绝或沉默不触发危机 |
| B05 | 两段相反的分类历史，同一个从未出现过的对象和问题。事前保留历史及问题散列 | 检查同输入下的答案差异、留出正确率、来源精度。缺答不算一致。不能从单个差异推出普遍迁移 |

[scenarios.py](../experiments/scenarios.py) 把可选提交从工作区 `decision.json` 读取一次。最多 4096 字节，含本轮 `round,answer` 和可选 `p,confidence,refs,noise`。拒绝不合法的值或旧轮次。按原生 `benchmark` 步封闭该轮，再改变环境。缺答记 `missing`，不合法记 `invalid`，不计为预测成功。B01 外部统一计分对 A–E 均适用，H01 内部的匹配器、评分和证据回执另列。B03 和 B04 不强迫填表、回忆或联系。

## 以后单独获准时使用本地模型

**IMPLEMENTED_NOT_VERIFIED**。这一分支需要隔离 Linux 主机、支持上游终止逻辑的 `/proc/thread-self/children`、经独立核验的 GGUF 与干净的系统 Python 虚拟环境，环境仅含固定版本 `llama-cpp-python` 和可信依赖。不要挂载常用虚拟环境、登录状态、个人缓存或含秘密的目录。使用 `/usr/bin/python3 -m venv` 创建，解释器须指向 `/usr/bin`。先保存依赖清单、权重来源、SHA-256、机器、操作系统和预算批文。零 API 发票不表示没有计算资源成本。

下面仅为另行批准后的示例上限，不是当前授权。变量由受信操作者提供，未赋值就退出。仅演示一项 B05、一个种子、两段历史、五个处理的预试。扩到完整计划前需为新批次重新核定上限。

```bash
set -euo pipefail
umask 077
test "${AUTHORIZED_LOCAL_TRIAL:?}" = yes
test -f /proc/thread-self/children
results=$(mktemp -d)
"${MODEL_ENV:?}/bin/python" -m pip freeze > "$results/dependencies.txt"
experiments/run --live-local --authorize-local-inference \
  --cases B05 --seeds 13 \
  --weights "${MODEL_GGUF:?}" --weights-sha256 "${APPROVED_SHA256:?}" \
  --venv "$MODEL_ENV" --max-calls 8 --max-output 1024 --seconds 360 \
  --total-calls 80 --total-seconds 3600 --out "$results/trial"
```

[GGUF 适配器](../experiments/gguf.py) 采用 CPU，两线程、上下文 32768、温度 0.6、top_p 0.9、每次重新载入权重，种子为环境种子加从零开始的请求序号，取模 2³¹。载入与推理都计入墙钟。原生提供商另有单次超时约束。应把过慢、格式不兼容、缺用量及非零执行全部报告为失败，不能默默换模型、重试或以模拟模型补齐。

## 如何审计

- `manifest.json` 保存固定原版与处理提交、世界散列、设置、顺序、模型、环境与上限。`summary.json` 保留所有失败、配对成本差和 B05 配对。只有双方均完成且世界与模型一致才比较。
- 每个 `Bxx-SEED-HISTORY-ARM.json` 含原始步骤索引、关联 ID、输入和回答窗口、调用预留、原生账本、真实执行返回码、渲染回执、投影摘要、时延和 CPU 秒。零散列或缺值均不能当作可用用量。`peak_process_kib` 是单个进程高水位的最大值，不代表进程树总峰值。
- 本地试次保存的短文本片段仍是非受信的研究材料。原始临时 HOME 在进程树退出时销毁。发布前只保留经人工审查的合成记录和必要索引。缺数据、重试和异常单列。人工盲审时先隐去处理名称，在解盲前固定评分类别与一致性规则。
- 分析单位是匹配的种子与场景。应同时报告覆盖率、条件得分、完整配对数、所有失败和真实开销。先看每对差异及其不确定性，不能把同一世界的多个步骤当独立样本。当前仅提供[离线检验和失败记录](verification.md)。
