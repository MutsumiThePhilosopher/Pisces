# 无指定任务的联合活动与空闲控制冷复验

冻结测试提交 `71563719b796b44d96152b5a72a23f752cb206c3`。工作区与干净检出各跑八项活动预检，以及两项异步收件记录对照。各类均在实际本机隔离宿主运行。模型、潮位历史和桌面内容使用离线夹具。预检计分以实际本机文件内容独立读回，运行收尾用同一签名 Journal 验证。原始身份保存在隔离目录。

`result.json` 是工作区与冷检出一致的活动摘要。`resources.txt` 依次记录冷复验的实际、用户态及内核态秒数。`desktop-score.json` 分列 128／129 个焦点事件的时点和收件覆盖。一条独立收件和一条设备焦点或缺口在第二次候选响应等待期间签名入账，并出现在第三次递送。每臂记录 5 次原生递送，外部模型请求 0 次。错误授权零记录，冷读重放一致，SQLite 投影字节未改动。正式 E 保持 `NOT_RUN`。 [二号源补丁、测试和评分器](https://drive.google.com/file/d/1VOLOPH4NJxk6XS3hhWRBqfQT5MzqM5Hr/view)

从 `contrib/pisces-h01` 运行，使用仓库依赖及实际可用的本机 Unix 套接字。二号桌面复验另需要其交接包指定的 A–E 组合夹具。

```sh
SHELLM_ENV=local PYTHONHASHSEED=0 PYTHONPATH=.:tests \
python tests/reap.py python -B -m experiments.self_model.autonomy_preflight \
  --out /tmp/pisces-grounded-autonomy-new.json

PYTHONPATH=. python -B -m experiments.self_model.score_autonomy \
  --control /absolute/path/to/isolated-control --grant authorized-grant-id
```

`PARTIAL` 标记试验窗口尚未覆盖 7,200 秒。单独的 `external_model_identity` 保留 `NOT_VERIFIED`，只通过真实供应商的外层凭据与结算独立核对。现行两小时 E11 使用此前冻结的候选；本地唤醒修复的证据来自这里的独立测试。 [运行合同和负结果](../REAL-AUTONOMY.zh.md)

三号 PA-01 的候选表概率边缘化已在官方 Frames 的 605 对公开前缀上冷复建。17 个稳定文件、56 个封存读出与第三线匹配。共用表和窄表都保留新字段命中为零及效用门失败的原结论，实跑模型调用与 GPU 使用均为零。`pa-gates.json` 只保留汇总结果，逐例记录和权重留在本地。 [候选表冻结包和独立评分器](https://drive.google.com/file/d/1tCuTy59vRK7mLNrSQM_LG62xSoJ6hhDi/view)
