# Pisces C 系列公开研究分支

固定研究基线：`maintenance/checked-handoff@3ec8497a52c09b352f122e67949d5ef7a7fe7b59`。仅增量研究目录；不替换生产 Gateway、Ledger 或默认调度配置。R5 原生候选仍为显式离线补丁，须审查后另行合入。

## 包含

- C-P0 / C02.1：有证据概念、关系与关注点、撤销、适当询问及候选；
- C-R5：持续照料循环、局部授权行动、结果验证、目标修订、重复抑制、日志与恢复，附合成试验及两份显式原生候选补丁；
- C-R6：通用的本地、显式授权 CSV 接纳和人工审核命题投影；支持跨语料修订、时序隔离和保守撤销。仅公开通用算法与合成测试。真实私人档案、个人画像、真实行号、私有回执及相关研究证据均未发布。源选择必须由可信宿主提供，代码不是授权来源。没有自动语义抽取或行动权限。
  
## 运行

```sh
cd contrib/pisces-h01
PYTHONPATH=. python -m unittest experiments.care_loop.test_chat_ingest experiments.care_loop.test_personal_bootstrap -v
PYTHONPATH=. python -m experiments.care_loop.harness_safe_cli --synthetic demo
```

实际 C-R5 研究入口见 `START_HERE.zh.md`，仅发布不含对话衍生标注的研究代码和技术文档。公开分支不是正式 Pisces 上线候选，完整实机交互、未见事件独立迁移、用户实际获益尚待验证。R6 的真实个人模型须由用户在私有环境独立导入；不要将其提交到 GitHub、模型 API 或日志。

公开检出不包含独立证据包。四项只读证据审计在原始证据目录不存在时明确显示 SKIP；目录存在但内容缺失或错误时仍按失败处理。一般回归使用 `PYTHONPATH=.:tests python -m unittest discover -s experiments/care_loop -t . -v`。
