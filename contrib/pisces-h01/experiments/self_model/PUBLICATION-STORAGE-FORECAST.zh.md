# PS-26／28 新文件发布的存储预测与误差归属

按 PS-26、PS-28、EX-14 和 EX-15 的要求，从 `06ecd23e6e7a52aab8ef8e10d9f46dd8012d8ec5` 冻结[四组协议](publication-storage-protocol.json)和[独立评分](score_publication_storage.py)。测试焦点是工作区已有目录中的单个新普通文件。预测在文件内容已于隔离暂存区生成后、Broker 发布前计算。使用暂存字节数与目标文件系统的分配单位，估计文件实占空间和发布后可用空间。预发布 Journal 记录绑定同一发布计划摘要，实际发布照常由原有效果闸门决定。 [Pisces 需求规格 v0.2](https://drive.google.com/file/d/1mAixBpPq1H89amNogTXB-Gyc1gb8K280/view)

候选 `8706a204f9d0657acf40d0de0e94dd7f892c7c1a` 先持久化发布回执，随后测量已经发布的文件与文件系统读数。同一任务下一次实际 H02 线协议收到与签名意图匹配的预测和观察。文件实占量由目标文件块数核对，整卷余量偏差标为未归因。其他任务的 H02 视图没有这条比较。此路径仅在纯合成授权的原生运行中启用。多文件计划、替换已有文件与新目录继续按既有发布边界处理，没有此预测。

| 冻结组 | 预测／独立实占字节 | 整卷余量残差字节 | H02 后续实际写入实占字节 |
| --- | ---: | ---: | --- |
| 正常 | 245,760／245,760 | 12,288 | 普通 69,632 |
| 另有 8 MiB 实际写入 | 245,760／245,760 | 8,400,896 | 精简 4,096 |
| 关闭反馈 | 245,760／245,760 | 12,288 | 普通 69,632 |
| 多文件计划 | 未估计／单个目标实占 245,760 | 未估计 | 普通 69,632 |

外部 8 MiB 分配由夹具在预测记录签发后、发布前完成。四组后续输出均由独立 H01 文件探针签名读回，每组一次尝试。在途回执重放一致，停止后零派送。Linux 私有 tmpfs 上实际发生的分配和文件效果已与固定响应器的选择分别计量。两批全程无外部模型调用和新增费用。

最初的后续夹具只验证了选择标签，两个文件的实际分配相同。增强夹具和评分器在 `fa766ff5e5003250cfee80d4cc570c791125ff30` 冻结，并对原基线 `fa59ff9bffae62dbf016dd81d8021efb175c99b9` 复跑同一夹具，补测提交为 `0dac46845ffea94f06703b5d8fef7a37bee3e611`，基线运行源码保持一致。基线 1/4，运行候选 4/4，增强候选两批墙钟 48.121 和 48.466 秒。后续实际内容为 546 或 65,571 字节。独立读回的块数确认了 65,536 字节的差异。 [原始轨迹、冻结评分与资源账本](publication-storage-forecast-evidence/)

旧存储回归 7/7，发布及停止闸门回归 6/6。保留初跑日志。第一次容量测试误用了 272 MiB，已恢复冻结的 96 MiB。发布组补齐独立轨迹环境变量，并在清洁复跑中取得完整的到期测试终态。最终两组墙钟 205.787 和 164.729 秒。 [兼容测试与初跑记录](publication-storage-forecast-evidence/)

## 复验

按[锁定环境](../three_line_integration/SUSTAINED-RUNTIME.json)配置完整 Git 检出，使用断网命名空间、只读源树和 272 MiB 私有 tmpfs。从 `contrib/pisces-h01` 运行，`OUT` 指向新的独立可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/publication-storage.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.publication_storage_trials.PublicationStorage
python3 -B -m experiments.self_model.score_publication_storage "$OUT/publication-storage.jsonl"
```
