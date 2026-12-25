# 持续运行隔离候选复验

本页记录从 `58fa31cd299695dc5992b3949b6865960ada0dc0` 开始的持续运行整合。输入及精确依赖见 [SUSTAINED-INPUTS.json](SUSTAINED-INPUTS.json)。本轮验证使用合成身份、临时工作区、有限预算和离线模型替身。

## 连续运行入口

现有 `Cognition.run` 负责本地观测、工作空间投影、调度及实际工具。签发合成候选授权时，使用 `rest_ms=0`。事件驱动验证同时启用 `Scheduling(exploration=False, listen_when_idle=True)`，在无就绪活动时继续等待 Inbox 信号。启用监听要求明确的零轮间休息授权。时间边际、角色撤回、轮数、调用上限和待对账效果由现有控制面判定。

从 Git 检出本文件所在提交，在 `contrib/pisces-h01` 目录运行。环境需支持本地 Unix socket 和项目原生执行隔离。输出目录须为新建的可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PISCES_SUSTAINED_SOURCE_TRACE=/path/to/output/sustained-source.jsonl
python3 -B tests/reap.py python3 -B -m unittest -v test_sustained_inbox \
  experiments.three_line_integration.native_sustained_sources
```

来源对照使用同一离线响应规则。规则从实际呈现的 H01 召回卡读取方向，缺失时记录暂缓。两臂均执行真实原生文件写入，由独立 `file/v1` 探针读回。启用召回时，撤回原始来源并加入新来源后，两次文件结果为 `west` 与 `east`，同一方向预测先证实、后证伪。关闭时，两次均暂缓，方向预测均证伪。H02 使用实际探针结算，记录绑定的预测、回执及状态引用。两个运行均通过 Journal 冷重放校验。这个对照覆盖给定响应规则下的来源选择，开放式模型及自主学习效果仍待实测。

## 固定工件证据

- 二号归档的 20 组、110 项和 81 条原始效果已离线复算。通过同一原生压力场景复现旧缺陷后，直接增量提交 `da412af13ded971f357b41923b0da936c0da48b0` 通过双臂。普通观测压力下去重窗占用由 32 变为 1，合格的文件测量压力达到上限 32 时保留既有唤醒路径。后续验收归档核算补丁通过六项证据引用检查。
- 三号固定 NI-5 公开数值重建在 `da412af` 的干净隔离工作树复跑四臂，SGD Brier 为 `0.716855743998`，MultiWOZ 为 `0.005360019524`，开启广播时存在签名呈现，关闭时为零，四臂原生行动数均为零。正式 CWM 使用及完整运行联合轨迹待验收。

## 正式验收

| 门槛 | 状态 |
|---|---|
| A 原冻结来源与修订用例 | NOT_RUN |
| A 隔离模型跨情境判断 | NOT_RUN |
| A 自然观察 | NOT_RUN |
| B 原冻结关切与帮助用例 | NOT_RUN |
| B 自然观察 | NOT_RUN |
| C 正式注意力竞争用例 | NOT_RUN |
| C 真实影响与资源收益 | NOT_RUN |
| D 原冻结自主回忆用例 | NOT_RUN |
| E 授权入口下真实桌面工作流 | NOT_RUN |
| E 开放调查与行动收益 | NOT_RUN |
| 正式 CWM | NOT_RUN |

NeoShoko 短时验收和 [七天实验](SEVEN-DAY-DRAFT.zh.md) 均为 `NOT_RUN`，正式部署需明确授权。
