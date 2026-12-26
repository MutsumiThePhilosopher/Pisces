# 冷恢复个人印象与无新消息关切

由四号在 `5486019651c4280835f296c5f558cc152f61283c` 上研发。当前试验全部使用虚构信息和离线提供方。代码复用原生签名 Journal、Care 审查和 H03 工作空间。恢复只带坐标，旧证据先以历史读取。没有新用户消息、既有任务或预写关切的试验让旧经历决定 H03 是否出现候选。

- [预登记](PREREG.zh.md)
- [迁移](MIGRATION.zh.md)
- [二号效果验收接口](HANDOFF.zh.md)
- [研究报告](REPORT.zh.md)

在补丁基线应用 ZIP 内按序列排列的补丁。从 `contrib/pisces-h01` 在支持原生 Broker 本地 Unix socket 的 Linux 隔离环境复现。四个并行 worker 是上限，路径使用全新的绝对目录。

```sh
bash experiments/personal_state/impression_care/verify.sh /tmp/pisces-impression-rerun 3 primary
bash experiments/personal_state/impression_care/verify.sh /tmp/pisces-impression-holdout 3 followup
PYTHONPATH=.:tests SHELLM_ENV=local python3 -B tests/reap.py python3 -B -m unittest \
  experiments.personal_state.impression_care.test_restore -v
```

复验包保存失败原确认、修正后的原样例回归及新冻结跟进集的逐试验 JSONL、独立评分、日志和资源。活动及效果 ID 是当次签名坐标，冷复跑重新生成。评分依赖的是证据关系与结果，资源用时依宿主浮动。

默认只在配置了合成 Care 回调且启用 epoch 复核的原生工作空间上评估。库 API 只能由已授权宿主从同一 Journal 的历史坐标打开。已安装旧版本无需数据迁移。直接部署、真实私有数据和模型外发均在本轮之外。
