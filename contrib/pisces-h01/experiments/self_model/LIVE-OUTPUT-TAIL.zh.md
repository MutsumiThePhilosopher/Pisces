# PS-26：高输出用量的计量概率回放

使用[既有真实 Flash 计量](LIVE-USAGE-FORECAST.zh.md)中的 180 笔匹配回执。在序号 n 的实际输出进入历史前预测其是否达到 3,072 token。前四笔预热，176 笔评分，沿用四个顺序窗口。最近 16 笔实际计量和累计计量均用固定 Beta(1,1) 平滑。两组近期历史分别纳入全部有实际计量的请求或只纳入已完成请求。计量未完成请求实际花费；不外推其未观测到的完整输出。 [冻结概率及报警门槛](live-output-tail-protocol.json)

| 提示信号 | Brier 误差 | 命中／21 | 误报／155 |
| --- | ---: | ---: | ---: |
| 累计全部计量 | 0.10688 | 0 | 0 |
| 最近 16 笔有效计量 | 0.11143 | 2 | 11 |
| 最近 16 笔已完成计量 | 0.10836 | 0 | 0 |
| 现有点估计达到高用量阈值 | 0.13068 | 0 | 2 |

报警阈值为预测概率 0.25。主对照相对累计组的 Brier 误差增加 4.26%，四个窗口没有一个胜出。召回率 9.52%，误报率 7.10%。冻结联合门 `FAIL`。近窗信号虽然多捕捉到两次高用量，仍未达到召回和校准要求。该探索复用此前已经查看过的计量序列，留出及跨负载行为仍待验证。现有 H02 点估计、H03 调度和行动授权继续沿用原逻辑。 [冷检出原始预测与逐项评分](live-output-tail-evidence/cold/)

冻结提交 `832b7130249b69788448185d3e77ad00e3d491ea` 的独立完整检出产出完全相同的 176 条预测和评分。独立有理数实现重核三种计量概率。反序输入被拒，修改某个目标回执不改变直到该目标的预测。复验未发起新模型调用或新增费用。 [独立计数](live-output-tail-evidence/rational-audit.json)

```sh
python3 -B -m experiments.self_model.score_live_output_tail \
  experiments/self_model/live-usage-forecast-evidence/receipts.jsonl --predictions "$OUT/predictions.jsonl"
```
