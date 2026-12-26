# NI-5 TicketTalk 用户轮 API 标注的独立冷复验

使用公开的人工模拟对话。预测锚点设在助手轮，目标为下一用户轮存档的首个 API 标注或 NONE。此前使用的分片 00–04 用于排除重叠对话和相同的规范化可见轮对。分片 05–06 拟合，07 标定，08–09 留出。各历史对照固定相同的当前数值查询，冻结预测后才计分。

| 冻结判据 | 冷复验 |
| --- | --- |
| 全部 512 段留出，176 段含目标。历史概率联合门 | PASS |
| 290 段严格匹配的换史 Brier 门 | PASS，改善 0.02081，95% 区间 [0.01069, 0.03183] |
| 已知目标首选 | FAIL，较换史提高 3.22 个百分点，配对区间跨零 |
| 同容量精确回执非劣 | FAIL，候选 Brier 高 0.00715，登记非劣余量 0.005 |

正确历史全组 Brier 为 0.41065，换史 0.42582，零态 0.44061。除严格匹配外，204 段采用较粗匹配，18 段未匹配并保留零换史差。助手轮的既有低覆盖结果依 [原 Taskmaster 复验](NI5-TASKMASTER.zh.md)。本轮指向存档中的模拟 API 标注。真实工具执行、实际行动收益、PS-06 和七天迁移仍为 `NOT_RUN`。

## 冻结来源与资源

三号交接包 SHA-256 为 `f50208987d31f4655967f0fa5a96128725729ff03839415e0327e780054643ed`，41 项包内清单匹配。核对固定提交 `d92cb6af3005f1dc09c39e75e7daf4a04905e00b` 的 10 个公开分片，逐项 Git blob 摘要一致。复用之前核验的 5 个分片并单独取得新 5 个，源树与数据只读挂载后断网复跑。去除运行时刻的配置与依赖、九项稳定摘要、最终评分均与交接匹配。 [冻结包与复跑命令](https://drive.google.com/file/d/1P1euRpjwtS7ekrpeAEpo5XJ8IEBwK1I4/view) · [TicketTalk，Bill Byrne、Karthik Krishnamoorthi 与 Saravanan Ganesh，Google LLC，CC BY 4.0](https://github.com/google-research-datasets/Taskmaster/blob/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-3-2020/README.md)

96 次封闭读出，开发和留出各 48 次，留出独立 logit 最大误差 `3.7532e-7`。每臂数值历史 64 B。主阶段墙钟 17.735 秒，CPU 18.584 秒，宿主峰值 249,556 KiB。全流程含独立评分墙钟 25.635 秒。外部模型调用和新增费用均为零。 [冻结记录、独立评分及资源](ni5-tickettalk-user-evidence)
