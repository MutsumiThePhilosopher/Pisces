# Pisces 三线隔离整合复验

隔离候选包含一号 LD-05、二号 v2 与三号 NI-5 的只读试验入口。原生演练沿用现有 Journal、工作空间、调度和权限。NI-5 发布评分、工程复验和正式验收使用各自的固定输入和结果。

## 已固定的来源

| 输入 | 版本 |
|---|---|
| 文字桌面 P0.2 | `80145ca73ff56c832cdf7f03c60d9bf64815f9e7` |
| Care R6 | `b662ffc6fabc1e1a752ede30cb1047f38c16968c` |
| 一号 LD-05 联合候选源码 | `1ae8cdc4b114f05e0c4230252a60f08d6afb9e7c`，源码清单 SHA-256 `9ab0f53d93a5dc9b34e0aec8dfcbedceea6ad79539b9fa07dc657f8cafc3baac` |
| 原 v1 冻结素材包 | SHA-256 `46b9b882937fbdd9dca626ab1a55ab0f3abdab27a7a9ee7ba7cc9f4ea833a47a` |
| 二号 v2 素材包 | ZIP SHA-256 `0afa1a9f504fd37336523fa7851dd39ee9ee75d8462610c5141eb3b3e987d1a2`，源码差分 SHA-256 `f6c8a4cc7d6a314c77719fcfa15c18de61d8cc9a29c912b0315a279d83e370df` |
| PA／SG 冻结世界 | 清单 SHA-256 `9a7d5cd7c094738c270f19521fdc646de3f9dd58ef0f46d69233321c8be60ce9` |
| 三号 H05-NC/I 源码包 | ZIP SHA-256 `cb1bed0908c364ee3261548ce45b95436441f4d071ad3669a76b42459e00b1b7`，交接说明中的固定基线 `f649baf84928ea6a967d872681ca6c10470141f6` |
| NI-5 对话发布清单 | `nc/ni/NI5-DIALOGUE-RELEASE.json`，预期 SHA-256 `20e814b924233ad01ac061196651cd1bbbe2d2cb956192619667c706e9f86eaa` |

运行时见同目录的 `v2-runtime.json`、`desktop-pty.requirements.lock` 和 `desktop-playwright.requirements.txt`，包括 Python、SQLite、Chromium 和桌面依赖的精确版本。B 组历史夹具在上述 Care R6 的独立 Git 归档上运行。一号的 Care 读回和 CWM 来源校验在联合树上运行。

## 重建与运行

在这个仓库的固定提交创建干净 Git 工作树。以下 Python 命令均从 `contrib/pisces-h01` 启动。历史素材从共享目录取得，先核对 ZIP SHA-256，再校验 `MANIFEST.sha256`。

```sh
python3 -B -m experiments.three_line_integration.frozen_ablations \
  /path/to/extracted/pa-sg /path/to/fresh-ablations
PYTHONPATH=.:tests SHELLM_ENV=local python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.three_line_integration.test_note_lineage test_workset_keep_inputs \
  test_workset_note_observations test_bound_note_tool_history test_current_impression_scope
```

工程复验包含 `a-board a-core a-recall b c c-window d e-drift e-stop e-workflows a-edit b-late-proof d-recertification source-feedback e-sensing`。逐组执行，输出目录需要为空或尚无该组。运行需本机 Unix socket，桌面组另需固定 Chromium 和桌面依赖。可设置 `PISCES_TEST_TMPDIR` 为已建立的隔离临时目录。

```sh
python3 -B -m experiments.three_line_integration.rehearse_ae \
  a-board /path/to/new-ae-results \
  --care-root /path/to/extracted-care-r6/contrib/pisces-h01 \
  --desktop-deps /path/to/pinned-desktop-dependencies \
  --chromium /usr/bin/chromium
```

来源修订与行动反馈另跑 `experiments.cd.native_ae_source_feedback_reuse.SourceFeedbackReuse`。可设置 `PISCES_AE_CHAIN_EVIDENCE` 指向新的 JSONL 文件，保留独立行动读回和 H02 反馈回执。

逐流排队修订的四种原生派送场景可单独复验。每个场景记录实际文件是否存在、行动回执数量、独立签名读回和冷重放结果。

```sh
PISCES_QUEUED_DISPATCH_EVIDENCE=/path/to/fresh-dispatch.jsonl \
  PYTHONPATH=.:tests SHELLM_ENV=local python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.three_line_integration.test_queued_dispatch \
  experiments.three_line_integration.test_queued_observation
```

## 配对口径

PA 保留同世界两段历史、同一牌序及可见范围。固定、调换历史、无关历史、经验关闭四个对照都与经验臂逐世界配对。指标为下一项查证选择的独立效用。

SG 固定共同环境和读数权限。新对照沿用 H02 的实际读取时点和次数、只替换仪器顺序，用于区分选源与节奏的作用。另一对照使用完全相同的可见读数，冻结后验与结案。独立评分在策略结束后读取事实标签。区间在冻结分层内对世界成对重采样，PA 两段历史始终同行。该分析对既有策略组件执行离线消融，实际写入、读回、递交许可和迟到回执由原生路径另行验证。

F8、配对 Slack 自述和 Care 拒绝对照单列。正式项目和 NI-5 的接收状态以本轮独立整合记录为准。

## NI-5 隔离演练

本轮为 Linux x86_64、CPython 3.12.14、NumPy 2.3.5、libseccomp2 2.6.0-2。NumPy 安装元数据 `RECORD` 的 SHA-256 为 `6b617ed2ee8397bdd738aa4e7d9985308d9481f21e372c0cfb657679a3288a9c`。历史桌面回归继续使用上面的固定依赖。使用含该 NumPy 版本的 Python 运行 NI-5 演练。

先从仓库根目录校验原样引入的 14 个源码和预登记文件。再从 `contrib/pisces-h01` 运行演练。可将 `PISCES_NI5_EVIDENCE` 指向新的 JSONL 文件。读取范围是显式提供的公开数值批次。

```sh
sha256sum -c contrib/pisces-h01/experiments/three_line_integration/ni5-source.sha256
cd contrib/pisces-h01
PYTHONPATH=.:tests SHELLM_ENV=local OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.three_line_integration.test_ni5_shadow
```

`read_shadow` 默认关闭。试验调用者显式启用后，读取注册表锁定的同源数值快照，并在同一个截止时间内返回有界的概率或基线回退。`forecast_draft` 对来源、状态版本、到期时间和原生预测载荷作检查。原生演练由持权的合成夹具显式登记预测，以验证现有 H02 预测结算、H03/CWM 呈现、广播开关及两路冷重放。后台调度仍走原本的权限和事实来源。

合成测试在独立临时树生成固定模型、数值查询和两份状态，再用对应的临时发布摘要驱动已锁定的 worker。源树的发布摘要保持固定。缺失的正式发布清单、运行锁、权重、快照和样例参照到齐后，按 H05 的三份 NI-5 预登记对正式发布单独复验。现有 PA／SG 世界与 NI-5 对话源的数值空间不同，PA／SG 的结果报告采用已有冻结消融口径。
