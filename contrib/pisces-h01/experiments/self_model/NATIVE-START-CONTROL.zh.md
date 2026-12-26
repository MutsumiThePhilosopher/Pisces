# PS-27 启动期间的人工控制与预算准入

从总整合 `5a9abb4637fa9f53558a64a550d70eaa845eb303` 出发。先冻结[启动控制协议](native-start-control-protocol.json)与[独立评分器](score_native_start_control.py)，并在生产修复前补入独立预算暂停组。夹具以现有签名 Journal、真实本地 dispatcher 和实际 SQLite 预算运行。控制从已有 Gateway 或操作者预算入口发出。夹具仅用屏障排列恢复、启动与控制的先后，并注入一次启动后的异常。两组正常工作的文件由 H01 独立签名读回。

基线在恢复期间收到全局暂停、终止或外部许可撤回时，仍创建预算并启动 dispatcher。全局停止最终挡住了工作；启动报错组还留下未暂停的预算。正常组和仅停止 responder 组都完成原生任务，但预算在启动确认前已可用。八组的完整启动判据均失败，原始负结果保留。

候选 `e3316efc4d4d14deb5c27b17729a51d14805972d` 使用同一预算库。授权检查通过才允许创建预算镜像，创建时保持待启用。dispatcher 真实启动并确认控制后，事务才启用该授权对应的镜像，独立人工暂停位始终保留。启用拒绝或启动异常会收尾已启动进程并暂停已有预算。

| 冻结场景 | 本地冷复验 |
| --- | --- |
| 正常启动、仅停止 responder | 每组保留一次 monolith 请求和一次原生文件发布，分别由签名观察者实际读回。关闭后预算暂停 |
| 恢复期间的全局暂停、终止、外部许可撤回 | 三组均零预算、零进程启动、零呈现与动作 |
| dispatcher 启动期间的全局终止、独立预算暂停、启动异常 | 三组都关闭已启动进程，保存暂停预算，零呈现与动作 |

候选的八组共 24 项判据均通过，旧作用域、预算和回执兼容回归 16/16。三个独立断网批次墙钟 18.524、5.458、10.755 秒；两批兼容回归墙钟 21.856、54.399 秒。零外部模型调用、零费用。真实模型自主维护收益、正式 A–E/CWM、物理跨机及七天迁移依各自验收记录。 [基线与候选的原始轨迹、评分和资源](native-start-control-evidence/)

## 复跑

按[锁定环境](../three_line_integration/SUSTAINED-RUNTIME.json)配置完整 Git 检出，从 `contrib/pisces-h01` 在断网命名空间、只读源树和 272 MiB 私有 tmpfs 中运行。`OUT` 指向独立可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/start-control.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.native_start_control.NativeStartControl
python3 -B -m experiments.self_model.score_native_start_control "$OUT/start-control.jsonl"
```
