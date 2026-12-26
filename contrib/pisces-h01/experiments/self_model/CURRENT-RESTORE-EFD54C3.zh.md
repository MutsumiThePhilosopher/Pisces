# 当前隔离候选的封存、归因与合成恢复复验

从已重新解包验证的 `Pisces-efd54c3` 源码 bundle 在独立目录检出 `efd54c39d5b2a2d5f78eb2b18dab7e1c369b4cb1`。运行模块与上一轮联合运行 `e913142c8f65d4cf240cce2a74cde602c8cf09db` 一致。实验使用真实本地进程和文件读回，以及合成身份、数据和提供方。 [同循环候选](JOINT-CANDIDATE-E913142.zh.md)

既有 `restart_verify.sh` 的 11 项工程用例通过，独立评分 10/10，与上一轮恢复候选的十项结果逐项相等。暂停的封存可读，原主体根和工作集可恢复，旧权限及旧 Soma 读数不进入新的自体评估。新授权须重新采样，实际 Broker 读取只有在签名动作父引用和独立读回吻合时才标为自身效果。旧基线曾误带旧 Soma 的原始阴性继续留档。该批测试墙钟 132.886 秒。 [原验收与之前的对照](RESTART.zh.md) · [冷复跑原始轨迹和资源](current-restore-efd54c3-evidence/)

四号新增的五个合成用例覆盖旧发生时间、来源校验、私域目的地约束、只读启动和按精确许可续接，五项均通过。测试入口还执行了 26 个既有 CWM 兼容用例，每项在原夹具和派生夹具各执行一次，合计 57 次执行全部通过，墙钟 237.964 秒。真实 R6.2 私有恢复仍为 `NOT_RUN`，原因是原发生时间的核验映射，以及目标身份获准只读恢复的原生签名 Journal 和现行许可核验入口仍待提供。 [四号已验收合成方案](../personal_state/private_cold/REPORT.zh.md)

本批运行使用 Python 3.12.14、SQLite 3.53.1，隔离工作目录上限 272 MiB。外部模型调用和额外费用为零。真实跨机、正式 A–E／CWM 及七天实验依原记录。按[恢复复建命令](RESTART.zh.md#范围与复建)运行第一批。第二批用 `python -B tests/reap.py python -B -m unittest -v experiments.personal_state.private_cold.test_private_cold` 复验四号用例和同一模块带入的 CWM 兼容场景。
