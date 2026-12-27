# 当前统一候选的 A–E 完整工程冷复验

冻结运行提交 `23b723a4ab7ee13ab2df1f9bded7c56ebce611fb`。主源码从已核验 Git bundle `bc6fcee3ac1e3117dfed1bd83a42cab11bf0b323` 新检出。B 使用二号原夹具指定的 Care R6 参考 `b662ffc6fabc1e1a752ede30cb1047f38c16968c` 独立检出。其余工程组均使用当前运行提交。二号 v2 交接中该参考目录的 61 个文件均与原 ZIP 匹配，原效果投影的分母保持 97 项测试及 68 条原始效果。 [来源指纹、实际环境及重跑记录](ae-engineering-23b723a-evidence/)

| 范围 | 原工程测试匹配 | 效果匹配 |
| --- | ---: | ---: |
| A 工作空间来源、修订及召回 | 41/41 | 21/21 |
| B 固定 Care R6 的关切、帮助及撤权 | 21/21 | 17/17 |
| C 目标进展、Inbox 修订及呈现窗口 | 13/13 | 8/8 |
| D 两跳召回与重新引用 | 6/6 | 6/6 |
| E 实际本地 Chromium 工作流、感知与停止 | 14/14 | 14/14 |
| 跨步骤来源反馈 | 2/2 | 2/2 |

15 组的原生测试、各隔离进程和外层启动器均返回 0。A 随当前源码继承了两项来源回归，也均通过，共执行 99 项。原工程分母不含这两项。四个独立评分反例分别改变过期 A 写入、增加 Care 重复效果、模拟 E 停止后输入和移除 D 整组，汇总均拒绝给出完整通过状态。前一轮四组工程测试通过而其外层启动器返回 1 的记录仍可核验，本轮使用逐组记录退出码的启动器重新执行了全部四组。 [前一轮工程子集](../self_model/NI5-CURRENT-OWNER-HANDOFF.zh.md)

Python 3.12.14、SQLite 3.53.1、Playwright 1.62.0、Chromium 156.0.8078.79。单组墙钟相加 1,618.725 秒，用户 CPU 1,034.691 秒，内核 CPU 332.326 秒，最多四组并行。各组运行于无外部网络的私有命名空间。用例使用合成输入和固定本地响应器。正式 A–E 十项、正式 CWM 及真实模型行为均标注 `NOT_RUN`，费用和部署为零。 [正式验收台账](SUSTAINED.zh.md#正式验收)

## 独立复建

沿用[原工程依赖和参考路径](AE-ENGINEERING-RECHECK.zh.md#复建)。在新目录 `WORK` 内准备两个固定检出，分别命名为 `main` 与 `care`。将[冻结计划](ae-engineering-23b723a-evidence/plan.json)和[并行启动器](ae-engineering-23b723a-evidence/run_missing_groups.py)复制到 `WORK`。`PYTHON` 为安装了冻结依赖的绝对解释器路径，`REFERENCE` 指向二号 v2 的 `native/evidence/ae-desktop-sensing-integration`，`SCORER` 指向证据提交中的 `contrib/pisces-h01`。

```sh
"$PYTHON" -B "$WORK/run_missing_groups.py"
git -C "$WORK/main" rev-parse HEAD > "$WORK/runs/candidate.commit"
git -C "$WORK/care" rev-parse HEAD > "$WORK/runs/care.commit"
cd "$SCORER"
"$PYTHON" -B -m experiments.three_line_integration.score_ae_rerun \
  "$REFERENCE" "$WORK/runs" "$WORK/plan.json"
```
