# PS-26／28 的后端限频与 H02 可用性

同一份签名授权给两个后端各设 2,000 ms 的最短请求间隔。旧 H02 在备用后端仍有配额时，把限频中的许可呈现为可用。真实 Gateway 在同一个签名账本上已拒绝该请求。候选让 H02 投影和原生提示复核都使用现有账本的限频判断。当前请求尚未呈现时，复核排除当前请求自身已登记的预约。实际预约、令牌和停止约束依旧由已有入口执行。 [冻结四组](provider-cadence-protocol.json) · [评分器](score_provider_cadence.py)

| 对照 | 实际 Gateway 事实 | 原 H02 提示中的备用后端 | 候选提示与独立文件读回 |
| --- | --- | --- | --- |
| 初次请求 | 两条后端尚无先前占用 | 可用 | 可用 |
| 1,999 ms | 第二次备用请求拒绝 `rate_limit`，未发给提供方 | 可用 | 不可用 |
| 2,000 ms 边界 | 第二次备用请求实际呈现及结算。再次达到边界时账本已开放 | 可用 | 可用 |
| 1,999 ms 投影，2,000 ms 编译 | 许可已开放，H02 原投影未刷新 | 可用 | 未知 |

最后一组保留尚未刷新的签名原始字段。既有呈现逻辑省去已经失效的可用性结论，四组普通请求仍各实际发布一次，并由独立签名观察器逐项读回。既有额度、后端槽位、真实本地动作、停止和 Journal 重放均通过。基线 `d89e9338ea1006b660e244f396793f080b37005c` 为 2/4，运行候选 `dfad54da73489af5c20036dbf8feec35901c243e` 两个独立完整检出均为 4/4。相关账本和现有限频回归 5/5，既有可用性和额度普通呈现回归 9/9。评分器拒绝四种修改过的负对照。 [原始轨迹、独立读回、资源和反例](provider-cadence-evidence/)

基线和两次候选墙钟分别为 38.132、41.120 和 38.120 秒。每组使用隔离身份、注入时钟、离线 DeepSeek 协议或规则替身，以及真实本地文件工具。外部模型调用及费用为零。真实模型是否据此提高决策收益、正式 A–E／CWM、物理跨机和七天依各自台账。

从完整检出的 `contrib/pisces-h01` 运行。环境为 Python 3.12.14、SQLite 3.53.1 和 272 MiB 私有 tmpfs，使用断网 Linux 命名空间。`OUT` 指向本次实验的独立可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.provider_cadence_trials
python3 -B -m experiments.self_model.score_provider_cadence "$PISCES_SELF_TRACE"
```
