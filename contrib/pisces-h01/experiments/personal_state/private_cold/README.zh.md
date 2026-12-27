# 私有个人状态迁移与无传输冷启动

## 一号的迁移与恢复步骤

使用已获准的私有宿主，先固定身份原生恢复副本、资料清单和核验时间。原生 store 和签名 Journal 的复制与恢复走运维已有备份流程。只复制获准范围，并确认复制后的存储和本地只读资料指向隔离位置。保留原始恢复点和逐项撤回能力。下面的入口要求已开启且通过授权检查的原生 Journal owner。

在 `contrib/pisces-h01` 下运行预检。在私有工作区内准备一个仅所有者可访问的工作目录。摘要取自原授权宿主的审核清单。

```sh
python3 -m pisces_h01.continuity.personal_intake prepare "$reviewed_export" \
  --approved-sha256 "$approved_export_sha256" --out "$private_dir/mount.json"
python3 -m pisces_h01.continuity.personal_intake check "$private_dir/mount.json" \
  --at "$review_cutoff"
```

`reviewed_export` 是已经审阅的最小量资料。输入、输出均用绝对路径，输出文件为 `0600` 并拒绝覆盖已有归档。工具只返回分类和总数。它允许两条来源路径。

- 已经取得公版 R6 `personal_bootstrap.combine` 产物时，调用 `experiments.care_loop.migration_bridge.pack(combined, identity=..., mapping=..., source_times=..., source_origins=..., require_source_times=True)`。`source_times` 由原授权宿主提供每条 `message_ref` 的实际 UTC epoch 秒。`source_origins` 为重复导出中的同一原始事件指定同一个已核验的句柄。这样可以复用既有 R6 审阅产物，无需重读整库。公版 R6 的名义 UTC 仅用于旧回放。实际迁移显式要求原始时间的独立映射。
- R90/R91 和 R92 的既有审阅卡可由原授权宿主导出为 `pisces.personal.reviewed-export/1`，顶层字段为 `schema, identity, subject, scope, as_of, entries`。条目精确字段列在 `personal_intake.COLUMNS`，包括原始来源、稳定句柄、原始经历、修订和被替代版本、字段类别、发生、审阅与截止时间、置信度和已审阅值。时间需带时区。`unknown` 和 `withdrawn` 的值为 `null`。条目可用不同顺序导出，转换器会按原生坐标和版本规范排序。已知过期与当前仍开口的事项分开核验。档案中的当前处境与未完成事项分别留在历史语境和历史未决栏。

以下代码供现有可信私有宿主调用。`permit` 与 `channels` 使用既有许可签发和校验服务。`verify` 核对挂载的身份、范围、当前 epoch、包摘要及精确绑定。`source_current` 核对每条来源当前授权、版本和内容摘要。`verify_local` 核对当前命名的隔离恢复副本、干跑批准及本地只读来源。它们是宿主接口，工件中没有伪造的授权实现。

```python
from pisces_h01.continuity.personal_dry_run import (
    check_mount, observe, offline_gateway, withdraw,
)
from pisces_h01.continuity.personal_runtime import MountedProfile, read

gate = offline_gateway(open_journal, approved_controls, existing_pair_digest)
profile = MountedProfile(permit, prepared_bytes, channels, verify, source_current)
trial = observe(gate, profile, verify_local)
baseline = read(gate, profile)
summary = check_mount(gate, profile, verify_local)
```

`observe` 只执行既有 H03 工作空间选举。`offline_gateway` 的原生双入口共享一个没有读端和写端的 Port。`observe` 拒绝任何已接传输、有计算占用或有派发队列的 owner。工具和消息循环未启动。隔离窗口内先取得同一 owner 零迁移历史的选举对照，再挂载已授权历史。候选由长期关切和当前证据推导，临时数字代号只用于本地辨认。观察结束会撤去代号和原生发布。Journal 中保留原来的签名挂载、收件和选举回执，资料值仍由批准来源读取。当前轮最多接受既有的 16 条活跃代号；超出时明确停止，避免手选关切或报告截断样本。

同一 owner 的重试返回原挂载回执。重启后根据现有许可绑定新的 owner epoch 和下一世代，再用 `check_mount(..., previous=baseline)` 检查历史、当前事实和回执的变化。普通旧配对自述保持原先的拒绝规则。需要延续的条目须由宿主独立批准 `PairedField.carry=True` 的精确绑定。核验通过还要求原收件属于同一配对、仍是原生最新版本、带有效期且仍新鲜。过期或被修订就进入保留待核验。历史完成和拒绝保留原来的决定语义。CWM 当前观察仍按现有核验器重读并重新确认当前事实。

要撤回，在隔离宿主上调用 `withdraw(gate, profile, trial.archive_ref, verify_local)`。用 `check_mount` 确认旧挂载不能再被读取。恢复点可按原来许可继续保持只读，退休过的许可不得重新挂载。正式宿主可复用已核验的资料包、绑定和核验实现，由原生入口签发当次有效许可和来源证明。只保留一份获准的最小审阅来源以及原生回执。

原生持续循环的可信宿主接入点是 `period_controller.run(..., restore_profile=...)`。宿主在当前身份的 Journal owner 和配对绑定建立后收到 `Gateway`，按该次 grant、epoch 和目标线程返回 `ApprovedLabels`。许可与来源复核由原批准服务提供。未配置接入、未绑定有效恢复点或许可核验失败时，原生 owner 继续处理普通输入。批准的别名参与现有 H03 选举。被选中的当前缺口可唤醒原有休眠线程，行动仍按既有工具和账户许可复核。别名撤回或原来源失效会清掉这次候选。E1 需另外验证实际模型在相同当前输入下能否因不同历史作出不同且合宜的选择。

## 二号的独立效果接口

私有工作区内保留 `blank_board`、`selected_board` 和 `archive_ref` 的原生签名坐标。独立核验器按坐标重放 Journal，对照候选、投票、当选及撤回。检查关切是否存在确切较新的缺口、是否已有结案或拒绝、是否只来自过期项、重复挂载是否重复选举。`trial.aggregate()` 只有脱敏计数，适用于共享工程状态。实际帮助必须从同次真实动作的原生回执以外独立读回，按 [既有效果约定](../migration/HANDOFF.zh.md) 验收。局部选举和准确的静默都单独记录。此干跑的真实效果恒为 NOT_RUN。

## 复验命令

从完整 Git 检出运行。测试只使用合成数据和隔离的原生 Broker。发行归档通过 `.gitattributes` 省略研究夹具 `tests/test_cwm_owner.py`，冷跑需要该夹具。

```sh
git checkout --detach 50f2f3a2a676e2f6ee96526fab459d8ec36807e8
bash contrib/pisces-h01/experiments/personal_state/private_cold/verify.sh
```
