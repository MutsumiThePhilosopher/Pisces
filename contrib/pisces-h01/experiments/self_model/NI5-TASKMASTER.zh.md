# NI-5 Taskmaster 公开轨迹冷复验

本轮独立复建固定 64 B 数值历史的只读影子读出。Taskmaster-2 三个真人角色扮演分组预测下一助手轮的首个实体标注。由一人编写双方对话的 TicketTalk 另列，预测助手轮首个模拟 API 标注。标注缺失用 NONE，当前数值输入在各历史对照臂相同。训练和开发标签用于拟合与标定，留出预测先封存再计分。

| 留出分组 | 对话／含目标标注 | 正确历史 Brier | 历史概率联合门 | 已知目标首选 |
| --- | ---: | ---: | --- | --- |
| 航班 | 448／206 | 0.65469 | FAIL | FAIL |
| 点餐 | 177／117 | 0.49901 | PASS | FAIL |
| 餐馆搜索 | 448／193 | 0.58776 | FAIL | PASS |
| TicketTalk 助手侧 | 448／14 | 0.04905 | FAIL | NOT_RUN |

点餐较换史的 Brier 改善为 0.02378，配对区间 [0.00763, 0.03990]。该组正确历史的首选准确率 76.81%，零态 78.26%。餐馆搜索在已知目标的首选准确率 38.74%，较换史提高 5.06 个百分点，该组整体 Brier 对换史的区间跨零。TicketTalk 的助手侧只有 14 次已标注目标，配对 Brier 的差值区间跨零，同容量精确非劣失败。原登记所用 TicketTalk 分片不等同于官方 TSV 分割。留出对话中 938 个采用完整结构匹配换史，580 个采用较粗匹配，3 个未匹配，保留其零换史差值。实际行动、PS-06 和 D0/D7 仍按各自验收。

## 来源与复跑

总整合基线 `dde43593756b1b81ee3ff2c06c94615a3ca99557`。三号源包 SHA-256 为 `98f1a8febe9d2968938dc79c762b65cf21c1fd00d575c88d72d6ae288007aaa7`，42 项清单通过。独立取得 Taskmaster 固定提交 `d92cb6af3005f1dc09c39e75e7daf4a04905e00b` 的 8 个 CC BY 4.0 原始发布文件，逐项匹配 Git blob 摘要。复跑只读挂载源码和公开输入并断网。去除运行时刻的冻结记录、12 项稳定摘要及最终评分均与交接匹配。 [三号冻结包及复跑方法](https://drive.google.com/file/d/1CU5i30cZa3BS6pqWkob_HSUPWrxv6GYN/view) · [Taskmaster-2 发布与署名](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-2-2020/README.md) · [TicketTalk 发布与署名](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-3-2020/README.md)

复跑 285 批封闭读出，开发 141 批，留出 144 批。独立留出 logit 最大误差为 `3.4054e-7`。主阶段墙钟 50.272 秒，CPU 51.150 秒，宿主峰值 261,816 KiB。含独立评分的整轮墙钟 64.781 秒。外部模型调用与新增费用均为零。版本、资源账、评分、原始数值工件摘要与来源核对在证据目录。 [冻结配置与独立评分](ni5-taskmaster-evidence)
