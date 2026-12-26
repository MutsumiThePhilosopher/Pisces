# PS-28｜原生 Shell 的自体边界

冻结旧运行时 `3ed573b` 与运行变更 `e913142c8f65d4cf240cce2a74cde602c8cf09db`。只比较同一授权下 Host 的接管时点。采样前 Host 未接管，旧签名游标确实记录不可用。Host 随后接管且允许 `monolith` 时，旧实现仍把不可用送到普通请求，该请求却成功由原生 Broker 发布文件。

候选在编译和首次呈现之间复验既有 Host 和授权控制。旧观察失效时，普通呈现将 `available` 与 `control` 标为未知，原 H02 游标保持签名历史。接管以后重新采样则呈现已观察的可用性。三个分组均实际发布及独立签名读回一次，原有 Journal 重放一致，正常停止后再次进入均被拒绝。工具能力描述附带空行动权。

| 对照 | 原签名观察 | 旧运行时呈现 | 候选呈现 | 原生独立读回 |
| --- | --- | --- | --- | --- |
| 先采样再接管 | 不可用 | 不可用 | 未知 | 对应实际呈现 |
| 先接管再采样 | 可用 | 可用 | 可用 | 对应实际呈现 |
| 关闭内感知 | 无自体视图 | 无自体视图 | 无自体视图 | 对应实际呈现 |

原冻结协议 v1 要求退出 Host 后仍显示指定字段。实际两版候选在退出后都未返回这一作用域的自体视图，另设未提交工作集的观察线程也出现相同结果。保留原判据的 1/3、1/3 和 1/3、1/3 两组阴性。v2 允许已退出作用域的视图整体撤下，仍拒绝把此前记录的可用性当作退出后的当前依据。使用未变更原生链路的新检出及独立 Git bundle 冷复跑，旧运行时 2/3，候选和 bundle 各 3/3，候选两份 v2 评分逐字节一致。

原生、工作空间与桌面回归首轮 17 项通过，Chromium 用例缺显式路径而跳过。核对宿主 Chromium 156.0.8078.79-1~deb13u1 的已安装脚本和可执行文件，再在无外网隔离中用合成网页单独复验，该项通过。模型为本地固定替身，文件、权限、桌面和观察者回执在宿主实测。真实模型决策效益与正式验收依既有台账。 [基线、原判据、两份候选和资源](shell-view-evidence/)

断网环境以 Python 3.12.14 执行。用 `PISCES_SELF_TRACE` 指向新轨迹，从 `contrib/pisces-h01` 运行。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
"$PYTHON" -B tests/reap.py "$PYTHON" -B -m unittest -v experiments.self_model.shell_view_trials
"$PYTHON" -B experiments/self_model/score_shell_view.py "$PISCES_SELF_TRACE"
```
