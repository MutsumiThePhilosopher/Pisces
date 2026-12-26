# PS-26／27／28 发布后存储测量的内存边界

原基线 `147a07d8320472012a06914bcf67ab45f693efb3` 的可选存储测量会一次读取整个文件。在发布意图和实际效果已签名记录后，可选测量的 `MemoryError` 曾使已经落盘的动作终态变为失败。发布前的可选估计也曾因同类错误阻止发布。候选以 64 KiB 为单次校验读取上限，继续核对长度、内容摘要、文件元数据和分配量。可选估计或测量无法分配内存时，只省略对应证据，原生发布闸门和已有物理回执仍有效。

| 冻结场景 | 基线 | 候选 |
| --- | --- | --- |
| 正常 | 一次已验证发布，测量可用 | 一次已验证发布，测量可用 |
| 实际 `RLIMIT_AS` 余量 1 MiB | 内核拒绝 6 MiB 新虚拟映射；最大读取请求 6,291,457 B，已有分配空间使读取成功 | 内核同样拒绝映射；最大读取请求 65,536 B，测量成功并呈现 |
| 发布前可选估计注入 `MemoryError` | 零发布 | 一次签名发布，估计缺失 |
| 发布后可选测量注入 `MemoryError` | 文件实际已落盘，终态失败 | 一次签名发布，测量缺失 |
| 发布后独立改动同长度内容 | 原发布回执保持，比较缺失 | 原发布回执保持，比较缺失 |

真实限额和两项注入分开判定。观测完成并恢复原限额后，从另开的文件描述符重读实际内容，逐项核对 SHA-256 和占用。后续固定响应器在同一授权内执行普通写入，并由 H01 签名独立读回。每个候选场景首次实际发布一次，停止后零新增请求。无外部模型调用或新增费用。上述限制为进程虚拟地址空间。本实验不含整机物理内存耗尽。

协议及评分初版为 `4e68a18`，原始夹具为 `c3cafc1`。先前的夹具在限额组观测到了内核拒绝，却还不能直接量出读缓冲。增强夹具在 `c282a61bc4bbbd86b57357010e3ca68a5027f5e0` 冻结了单次读取上限和实际请求观测。原基线与增强夹具提交为 `bde4440d737d32464053fea2bb7aa0ee4bb5d63c`，运行文件与原基线一致。运行修复为 `f4fee3ee48a115dd89e279b4e3f9e74d159fc1cd`。增强评分候选 5/5、基线 2/5。候选两组墙钟分别 55.519 和 87.896 秒，基线 53.355 和 88.162 秒，四组的原生测试命令均退出 0。 [原始轨迹、逐项评分与资源账本](publication-observer-memory-evidence/)

## 复验

从完整检出的 `contrib/pisces-h01` 在断网 Linux 命名空间、只读代码和 272 MiB 私有 tmpfs 中运行。将 `OUT` 指向独立可写目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/publication-observer-memory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.publication_observer_memory_trials.PublicationObserverMemory
python3 -B -m experiments.self_model.score_publication_observer_memory "$PISCES_SELF_TRACE"
```
