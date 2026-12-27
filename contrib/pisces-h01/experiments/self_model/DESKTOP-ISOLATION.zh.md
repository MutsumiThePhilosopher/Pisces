# PS-28 桌面边界变化后的自体视图

运行基线为 `dcb47732a998757738e812dc7657d8a946a3fde9`。补丁 `74f8bfe8dd40fb73d1c32b0f1e25b7a5cdc7b92a` 将桌面陈旧观测的撤下范围缩到桌面字段。普通原生请求的其余 H02 自体视图继续来自同一签名游标。新编译的消息通过原校验绑定实际呈现的字段，已预约的旧桌面权限仍在首次派送前重新核对。

| 实际本地 PTY 条件 | 首个预约 | 后续呈现 | 独立动作读回 |
| --- | --- | --- | --- |
| 设备和许可持续有效 | 正常呈现 | 原设备、持续身份、Shell、实测宿主空间 | 一次发布 |
| 预约后撤权 | `changed_before_send`，零发送 | 省去桌面字段，保留持续身份和 Shell | 新普通请求发布一次 |
| 预约后换代 | `changed_before_send`，零发送 | 省去旧代次，保留持续身份和 Shell；后续采样记录新设备 | 新普通请求发布一次 |
| 已呈现后撤权 | 原请求继续 | 原首次呈现作为历史凭据 | 一次发布 |

两组派送前变化均保留原签名游标，并在直接重新编译时保留仍有效的实测宿主空间。实际重派前，签名观察者产生了不同样本，且新样本缺少当前 owner 标记。既有 Soma 校验因此将旧空间读数置为未知，持续身份与 Shell 保持可见。旧请求的预算预留已撤回，适配器发送与动作均为零。每组仅一次独立签名文件读回。授权指纹不变，停止后再次派送被拒，Journal 可精确重放。

冻结 v1 试图要求原宿主读数在重派时保持数值相等。旧版本和首个修复候选均为 2/4，原轨迹留档。诊断明确观察者替换后，冻结 v2 增加了从观察者签名分别核对直接编译与真实派送的条件。v2 的旧候选仍为 2/4，修复候选为 4/4。原首发与撤权结算评分在 v2 两端均通过，桌面边界原九个场景、Shell 原三个场景也通过。

所有动作在合成身份和真实本地工具下发生，响应来自固定离线替身。外部模型调用与费用为零。真实模型决策收益、正式 A–E／CWM、物理跨机与七天依原台账。 [新判据](desktop-isolation-protocol.json) · [原判据](desktop-isolation-protocol-v1.json) · [读回、阴性和资源](desktop-isolation-evidence/)

断网 Linux 中使用冻结的 Python 3.12.14，并设置 `PISCES_SELF_TRACE` 指向新轨迹。从 `contrib/pisces-h01` 执行。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
"$PYTHON" -B tests/reap.py "$PYTHON" -B -m unittest -v experiments.self_model.desktop_presentation_trials
"$PYTHON" -B -m experiments.self_model.score_desktop_isolation "$PISCES_SELF_TRACE"
```
