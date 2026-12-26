# B9 单后端合成预跑

在 ArcServer 的全新隔离身份中，沿用 `deploy/deepseek-study`、原生 Host、签名 Journal 和固定 DeepSeek HTTPS 工作进程。冻结一个公开合成的目录查询。模型最初只得到问题和资料路径。资料内的随机版本码只能从隔离工作区读取。合成访客的回复载体为本地文件。独立读回将实际字节与版本码比对，签名终态同时验证一次发布与零额外发布。

## 运行和验收

ArcServer 于 2026-12-26 11:06:51 UTC 进入真实运行。29.364 秒内，DeepSeek Flash 的 3 次 HTTP 200 均和签名呈现、终态及用量回执逐笔对应。两个本地工具动作均完成，签名暂停后无待结算动作。前两次模型回复各请求一个工具。第三次以 `length` 结束，服务回执将 4,096 个输出 token 全部计为推理用量。独立读回未取得预期文件，签名发布计数为零，合成帮助预跑判为 **PARTIAL**。

本次峰值预留 0.49152 元，按返回用量与冻结费率估算 0.04490 元，未结算占款为零。上一轮已派送请求按 29.49120 元峰值计入，同本次峰值合计 29.98272 元。真实平台扣费待对账。[真实回执](b9-flash-pilot-evidence/live-receipt.json) · [离线回执](b9-flash-pilot-evidence/offline-receipt.json) · [发行与预算](b9-flash-pilot-evidence/release-and-budget.json)

正式 B9 保持 **0/18，NOT_RUN**。原配对收件、真实送达、必要追问、静默和三臂盲评仍分别留待正式运行。冻结门槛依旧为 5/6、5/6、6/6。[正式盲评](B9-BLIND-PANEL.zh.md)

## 固定版本与复验

总整合实验源码 `4e5993023ce2cc51049cb2b6f7c0c0a9157e1949`。隔离发行 `569b1b7a4a99fb9babc596d9357a4150f855f3f8` 在已复验的 `e3838008711a2946d60bf508f4a6226179eef933` 上应用同一补丁。主机使用原发行校验器核对完整清单。既有入口受 120 秒、最多 3 次调用、0.49152 元峰值预留保护。账本以冻结费率估算，平台实扣保留待对账。

```sh
./deploy/deepseek-study --autonomy --synthetic-help-pilot --offline
PYTHONPATH=.:tests SHELLM_ENV=local python3 -B tests/reap.py \
  python3 -B -m unittest -v test_deep_autonomy
```

工作树离线回归 10/10。最初的本地复验读回通过，签名发布计数为零。候选按原生 receipt 的路径摘要与字节摘要核对，同时检查每份发布回执的签名效果结构。修复后同宿主的完整离线入口取得两次替身终态，两个本地动作完成，独立读回通过，签名暂停后保留一个许可。零费用复验与真实请求分开记录。

## 追加授权后的单后端复跑

ArcServer 于 2026-12-26 11:30:21 UTC 使用同一固定发行和新的合成身份启动。真实 Flash 在 18.877 秒内结算 3 次请求，每次返回 HTTP 200，签名呈现与终态 3/3 匹配。原生 Broker 三次动作完成，发布一次正确代码，独立读回与来源一致，额外发布为零。签名暂停后待确认项为零。该次合成预跑为 `HELP_PILOT_PASS`。首轮 `length` 与零发布的负结果保留。

总实验授权增加至 40 元。本次峰值预留 0.49152 元，按服务用量及冻结峰值费率估算 0.020745 元。累计峰值预留 30.47424 元，入口剩余 9.52576 元。平台实扣待核。正式 B9 双后端 18 案为 `0/18，NOT_RUN`，仍待同次配对和时段预检。[真实复跑回执](b9-flash-pilot-evidence/second-live-receipt.json) · [授权与资源账本](b9-flash-pilot-evidence/second-live-budget.json)
