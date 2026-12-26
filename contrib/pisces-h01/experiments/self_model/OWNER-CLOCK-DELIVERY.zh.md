# 自主运行与独立回执复验

## 两小时 E11 与真实模型的不同结果

| 运行 | 观测结果 | 验收 |
| --- | --- | --- |
| E11 有依据臂与空环境臂 | 在同一宿主上连续采样 7,200.025 秒。两臂各有 121 份采样和 120 次 Journal 签名时钟更新。各自的全局暂停、签名停止、停止前校验和与空结算均经独立重放 | `PASS`，本机时钟、稳定性与控制 |
| ArcServer DeepSeek 无时长待命 | 23 分 30.028 秒，15 次活动开始，180 次模型输入呈现及外部终态，171 个本地动作完成、5 个失败。外部收件和桌面输入均为零，关切变化为零，归因到动作的网络读回为零。按峰值预留 29.4912 元，合同上限 30 元 | 既有准入返回 `budget`，待命报告 `ENDED`，两小时真实模型评分 `PARTIAL` |

E11 两臂合计观测到的 CPU 消耗为 68.193 秒，RSS 上界为 74,712 KiB，实验目录峰值为 3,095,415 字节。两臂模型调用和动作均为零。冷评分与原评分逐字节一致。运行代码在 `bd85b524836bad176a8ccaf1ec5d893d44592fbb` 固定，时长、采样节奏与资源界限随该代码冻结。独立评分器于开跑后、收尾前提交在 `27543a0b1a02edcfd065c0f9cb5924ac123bab8b`。

ArcServer 使用隔离发行 `28d59e85c38727f929f09966326a8a07fb6ebe86`。该时段省略了运行时长，受有限租约和 180 个原生请求槽控制。预留金额是本地峰值账本数，实际平台扣费未核对。真实模型回执支持确认活动和结算。任务有效性、关切收益、长期维持和同条件消融均未由这次运行验收。

用户授权的费用上限为 30 元，并明确不设调用次数上限。这次运行实际触及代码保留的 180 个单次工作槽。服务器终态 `runtime.stopped` 记载已用 180、剩余 0、待结算为空。按原本地峰值预留口径，30 元扣除 29.4912 元仍有 0.5088 元空间。入口保留的槽位上限造成提前停止，实际扣费仍待独立核对。金额作为唯一预算计量的运行入口尚未验收。

## 二号配对回执与三号负结果

- **B 配对回执**。`513578844c87e6ae9eb3276082b5bff6e661a2cd` 将同授权代次的首答、分段、续答及投递边界纳入只读观察器。复用同一签名 Journal，保留直接父引用的限制。五项本地对照在当前树与干净检出一致，覆盖三段首答与主动分享、读文件后续答、途中更正、回执丢失及派送前到期。合计可确认 9 个模拟送达，丢失回执的一次传输保持未知，派送前到期记录零次传输。外部模型请求和外发均为零，正式 B 为 `NOT_RUN`。[二号 B 交接的原服务器副本可由共享状态查阅](https://drive.google.com/open?id=1_rdZkl1tJQ4JwfPhQ4mHeN-la01J7MzF)
- **PA-01 请求集合**。复建 611 对公开 Frames 前缀，1,222 条封存预测的最终独立评分与交接包一致。新结算增加 51 条合格请求；模拟注意固定成本门为 `FAIL`，结构化条件下候选两次预留均未命中。自然未见组为 `NOT_RUN`。[三号 PA-01 冻结包](https://drive.google.com/file/d/1K-c08zKZiLHMsXp9ldmi4riPFusAymRV/view)
- **NI-2 共享残差**。原生回执复建核对 42 个封存会话，独立评分一致。历史恢复 24/24，新增共享机制收益 0/16，保持 1/48。未引入运行候选的注意或行动路径。[三号 NI-2 冻结包](https://drive.google.com/file/d/1irDQDfrIVAzsiGHGi05aTBcHgspPz88I/view)

## 冷复跑

在 `bd85b52` 的 `contrib/pisces-h01` 中用本机 Python 运行有实际单调时钟的冻结实验。将 `RUN` 设为新目录。两小时运行期间的意外退出和停止回执缺失保留为部分结果。

```sh
PYTHONPATH=. python3 -B experiments/h02/actual_owner_clock.py --out "$RUN" \
  --seconds 7200 --interval 60 --projection-ms 60000 --cpu-limit 300
```

从 `27543a0` 的同一相对目录重放评分。共享原始记录含合成监控采样及终态。签名重放需要原实验目录或独立冷启动，同目录密钥仍保管在隔离宿主。

```sh
PYTHONPATH=. python3 -B experiments/h02/score_owner_clock.py "$RUN" --stopped
```

用 `5135788` 的 `contrib/pisces-h01` 中的原生夹具复跑 B。为两份固定源码树分别使用新输出目录，再比较两份结果。

```sh
export SHELLM_ENV=local PYTHONHASHSEED=0 PYTHONPATH=.:tests
python3 -B tests/reap.py python3 -B experiments/self_model/test_b_delivery_observer.py --out "$OUT"
python3 -B experiments/self_model/score_b_delivery.py "$OUT" "$COLD"
```

正式 A–E 的十项原裁决均为 `NOT_RUN`，正式 CWM、真实跨机迁移及七天迁移实验亦为 `NOT_RUN`。本批证据对应现有交付中的控制与归因条目。[需求追踪](TRACEABILITY.zh.md) · [独立评分](owner-clock-evidence/stopped-score.json)
