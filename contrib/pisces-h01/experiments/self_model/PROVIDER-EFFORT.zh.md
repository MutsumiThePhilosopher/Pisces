# PS-26／28 的后端可用性核对

原 H02 将“后端有剩余许可”误报为“当前配置可用”。如果授权指定 `max` 而备用后端只支持 `high`，或授权为 `high` 而备用只支持 `max`，Gateway 均明确拒绝 `unsupported_effort`。候选在同一 H02 自体投影和原生请求的签名重核中，将两组都报告为不可用。角色未获许可仍以 `export_denied` 拒绝。后端支持 `high` 时，现有 Gateway 通过本地 DeepSeek 协议夹具实际呈现和结算一次。 [冻结四组](provider-effort-protocol.json) · [源码](../../pisces_h01/continuity/self_model.py)

校准基线 `743880b200c6ac103ad869be20dd60035a47630a` 为 2/4，完整检出 `20d1275e319fb3bee902a3283fe77b8934a9acbd` 的两次隔离运行均为 4/4。两个检出的运行代码差异只有 `self_model.py`。四组的普通原生请求实际各发布一次，独立签名观察器读回同一 H02 布尔值。校准后的配置兼容组存在已知的备用请求结算，原生提示中的剩余额度为 5。拒绝组未发出备用请求、未占用许可，原生提示中的剩余额度为 6。每组验证同一 Journal 重放、停止、权限指纹和无重复发布。在四种反例中注入错误可用性、重复发布、额外许可或丢失停止，评分器均拒绝。 [评分器](score_provider_effort.py) · [原始轨迹、资源及反例](provider-effort-evidence/)

保留初始夹具的负轨迹。直接从已接管原生预算镜像的 Host 内提交一个独立 Gateway 请求时，该请求没有原生 Launch，调度在呈现前关闭。校准将独立 Gateway 请求放在 Host 接管前执行，随后通过同一个 Journal 和授权运行普通原生读回。受支持组和所有拒绝组仍使用预先声明的同一角色、推理档位、预算和可用性判据。隔离资源和后端提示回归 17/17，既有 DeepSeek 及成对权限协议 15/15。两次候选四组耗时 42.492 和 42.258 秒，校准基线 42.433 秒。外部模型请求及费用为零，真实模型判断收益、正式 A–E／CWM 及跨机恢复仍依各自台账。

从完整 Git 检出并进入 `contrib/pisces-h01`。使用 Python 3.12.14、SQLite 3.53.1、原锁定依赖、无网络 Linux 命名空间和 272 MiB 私有 tmpfs，令 `OUT` 指向可写的证据目录。整合候选的一般依赖、公开输入和持续运行入口见 [联合复建说明](CURRENT-JOINT-RECHECK.zh.md)。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.provider_effort_trials
python3 -B -m experiments.self_model.score_provider_effort "$PISCES_SELF_TRACE"
```
