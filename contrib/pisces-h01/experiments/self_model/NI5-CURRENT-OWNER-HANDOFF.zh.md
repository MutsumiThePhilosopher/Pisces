# PS-27／28 与 EX-20｜当前候选的 NI-5 异步复验和接管边界

运行源码固定为 `23b723a4ab7ee13ab2df1f9bded7c56ebce611fb`，Git 树 `17bb6253ec9ff20ab504ff2a08c73b2bb927adfc`。从独立 bundle `bc6fcee3ac1e3117dfed1bd83a42cab11bf0b323` 重新检出。三号的固定审计只更新候选和树身份，14 项源码及 10 项公开种子 101 工件匹配。第三线验收锁、实验方式和判据沿用原交接。 [交接与复建](NI5-PEER-CANDIDATE-74F8BFE.zh.md)

| 当前候选复验 | 结果 | 资源 |
| --- | --- | --- |
| 两库异步只读接口 | 12/12，576 个固定概率匹配。暂停、过期和原所有者退出各两例均零发布，输入改变时回退为空概率 | 24.27 秒，最大 RSS 34,536 KiB |
| H02／H03／CWM／Care 与桌面 | 3/3，四次原生文件效果有独立签名读回。仅当前来源的修订使固定响应器由 `east` 转为 `west` | 45.00 秒，最大 RSS 44,824 KiB |
| 未过期结果跨所有者接管 | 当前源码与独立包各 3/3，评分逐字节相同 | 两个完整命名空间进程墙钟 13.32 与 13.16 秒 |

接管实验使用原生 Journal、Gateway、H02 投影和 H03 工作空间。影子请求均使用锁定 MultiWOZ 种子 101 的实际本地计算。三个对照先在原所有者得到相同的 `request` 概率 `0.0732121542096138`，并暂缓发布。在同一所有者内收集时，Journal 记录原投影绑定的影子结果。交接到新代和新授权后，即使旧结果仍未到期，尝试收集时也无签名发布。只有新所有者明确启动新影子计算时，才由新授权携带新的 H02 和 H03 引用签名发布一次。冷重放六条轨迹均无算力请求、正式预测登记或工具动作。旧结果在收集时距到期仍有 969～1,916 毫秒。

冻结 `6a0e5ff4` 后首次模块发现额外带入三项已有同循环回归，各次六项均通过。`4ca72758` 收紧测试发现范围，独立冷跑严格各执行三项新对照。原六项运行与原始证据保留。计分负对照拒绝四类改动，覆盖旧结果注入、复用原投影、添加行动权限以及用到期混淆接管。接管资源文件中的 bwrap 外层 RSS 和 CPU 仅描述外层进程，上表采用墙钟。

真实数值计算、固定模型替身响应和工程回归单列。外部模型调用、费用和部署均为零。正式 A–E／CWM、真实 R6.2 私有恢复、物理跨机和七天实验依原台账。 [原始轨迹、评分和资源](ni5-current-handoff-evidence/)

在当前候选额外复跑二号既有工程夹具的 4 组，共 10/10 测试，10 条效果投影逐项匹配。覆盖 A 工作空间来源修订、C 最近呈现窗口、D 同文本重新核验证据及 E 桌面显式停止。四份组内运行回执均为退出码 0，独立对照评分均 `PASS`。外层并行启动器返回 1，11 个本批未选组在汇总中保留 `NOT_RUN`。原有全套工程复验结论仍以其固定提交为准。 [原生子集原始记录](ni5-current-handoff-evidence/ae-current/) · [既有 15 组工程复验](../three_line_integration/AE-ENGINEERING-RECHECK.zh.md)

复建可按[三号原命令](NI5-PEER-CANDIDATE-74F8BFE.zh.md)装配当前提交，仅在交接包预登记内同步候选和树值。两次复验的跨版本比较使用 `check_current_ni5_audit.py PEER_PACKAGE PEER_REPLAY CURRENT_REPLAY_ROOT`。在与原审计相同的断网环境中，从 `contrib/pisces-h01` 使用如下命令执行接管对照。`OUT` 为独立空输出目录，`EXAMPLES` 为装配后的绝对路径。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_NI5_FIXED_EXAMPLES="$EXAMPLES" PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
"$PYTHON" -B tests/reap.py "$PYTHON" -B -m unittest -v experiments.self_model.ni5_owner_handoff_trials
"$PYTHON" -B -m experiments.self_model.score_ni5_owner_handoff "$PISCES_SELF_TRACE"
```
