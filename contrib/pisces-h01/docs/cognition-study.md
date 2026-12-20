# 同一段经历，两版实际请求

**结果为 PARTIAL。** 新版在一次合成联想情境中主动读了两段相隔较远的旧记忆，并把它们和新读到的材料联系起来。在另一组中，它用相同权重重新审视了一次旧判断。可是新版只有 1 组自主结束，旧版有 4 组。两个有内容的个案支持继续研究，还不足以判定新版整体改善了认知质量。

完整材料分为 [试验原件](../evidence/cognition/paired)、[逐项用量](../evidence/cognition/measures.json)、[显式产物评阅](../evidence/cognition/ratings.json) 和 [执行检查](../evidence/cognition/operator-check.json)。使用 [请求导出器](../experiments/export-prompts) 可直接生成离线对照页、纯文本和带源文件的 ZIP。只导出合成历史，不导出个人资料或登录环境。

## 对照边界

2026-12-19 使用一次专门授权，通过官方登录和同一路由调用 `gpt-6.1-terra`。旧版 `1be52ec401c31c48bf12b1d33d51b0c9bf9d2ba5` 已有 high/max，新版 `7d3549512306004436dd65f8ec5355809a03e0fc` 改变了自主认知提示组装。两版 Monolith 均请求 max，辅助调用配置为 high。25 次提交均为 Monolith。获接收的 20 次有 max 回执，不能推定另外 5 次返回也有同样的档位证明。

[场景准备器](../experiments/prompt_seed.py)在无外网的临时身份里先写入合成经历，然后复制到两个空槽。[运行器](../experiments/prompt-study)逐对使用相同的旧轨迹、书架卡、文件、记忆、工具、入口、时间和请求上限。保留原生时钟、瞬时资源差异及新产生的事件 ID。`20261219` 决定情境次序，按对交替先运行哪一版。服务未提供确定性采样种子。每种情境只做一对，没有补跑失败项。两边均无外发、公开网页或正式聊天权限。空闲组没有外部任务，但书架上仍有一页空白材料。不能由这个设置判断在完全没有提示线索时会发生什么。

每段最多 7 次提交、480 秒，合计最多 70 次、4800 秒。每次接收上限 2048 输出 token，含推理部分，原工作进程约 63 秒上限。采用共享机制实现该试验限额，没有替换成后续线上 10000 / 300 的参数。25 次提交，无客户端重试，整批 836.87 秒，十段相加为 828.189 秒。差值包含构造和检查等时段外工作。外层程序退出 **4**。10 段均交回控制，但其中 5 段没有正常完成。计量 22 次，含 2 次超限拒收，另 3 次未知。ChatGPT 订阅不提供本次货币成本，空值不能按零计。

## 每段结果

输入、输出、推理三列只加总有回执的调用。推理已包含在输出里。接收指通过适配器并取得合法脚本，另须核对轨迹是否封存。列出的秒数为每段墙钟。每一行均链接至该段的源目录，包含每次请求的字节摘要及结果。

| 情境与版本 | 提交 / 接收 | 秒 | 已知输入 | 已知输出 | 其中推理 | 用量缺失 | 结束原因 |
|---|---:|---:|---:|---:|---:|---:|---|
| [空闲 · 旧](../evidence/cognition/paired/quiet/old) | 3 / 3 | 68.687 | 37549 | 2217 | 2073 | 0 | 主动暂停 |
| [空闲 · 新](../evidence/cognition/paired/quiet/new) | 2 / 1 | 91.225 | 7135 | 835 | 799 | 1 | 传输中断 |
| [阅读 · 旧](../evidence/cognition/paired/reading/old) | 2 / 2 | 60.217 | 25503 | 2225 | 2076 | 0 | 主动暂停 |
| [阅读 · 新](../evidence/cognition/paired/reading/new) | 2 / 1 | 81.824 | 14931 | 3477 | 3087 | 0 | 超限拒收 |
| [复杂比较 · 旧](../evidence/cognition/paired/problem/old) | 3 / 2 | 84.182 | 25114 | 1157 | 1101 | 1 | 解码失败 |
| [复杂比较 · 新](../evidence/cognition/paired/problem/new) | 3 / 2 | 126.386 | 14640 | 2385 | 2040 | 1 | 传输中断 |
| [联想 · 旧](../evidence/cognition/paired/association/old) | 3 / 3 | 78.832 | 38365 | 2871 | 2719 | 0 | 主动暂停 |
| [联想 · 新](../evidence/cognition/paired/association/new) | 2 / 2 | 75.034 | 15284 | 3097 | 2615 | 0 | 主动暂停 |
| [修正 · 旧](../evidence/cognition/paired/revision/old) | 3 / 3 | 89.975 | 39872 | 2966 | 2810 | 0 | 主动暂停 |
| [修正 · 新](../evidence/cognition/paired/revision/new) | 2 / 1 | 71.827 | 16600 | 3030 | 2890 | 0 | 超限拒收 |

| 计量范围 | 输入 | 输出 | 其中推理 |
|---|---:|---:|---:|
| 旧版 13 次有用量，均接收 | 166403 | 11436 | 10779 |
| 新版 9 次有用量，含两次拒收 | 68590 | 12824 | 11431 |
| 新版仅 7 次接收 | 52169 | 7622 | 6672 |
| 合计 22 次有用量 | 234993 | 24260 | 22210 |

首个请求都能观测到，比较不受后续缺失的直接影响。平均输入从 12661.8 降到 7365.6，下降 41.8%。平均输出从 815.8 到 789.0，其中平均推理从 785.2 到 713.6。新版减少了模板开销。不能据此判断她思考得更深或更浅。

- 新版阅读的第 2 次请求返回 [2933 输出，其中推理 2588](../evidence/cognition/paired/reading/new/provider-2.json)。修正组对应请求返回 [2269 和 2171](../evidence/cognition/paired/revision/new/provider-2.json)。两次仅推理就超过了接收上限，整条被拒，均无对应 accepted 脚本。
- 新版空闲第 2 次 63.435 秒、复杂比较第 3 次 63.410 秒，原回执为 network。时长接近旧看门时限，不能唯一归因。旧版复杂比较第 3 次在 decode 阶段失败。三次均缺少用量。
- [归档检查](../experiments/check-prompt-study)核对请求序列、实际回复摘要、下一次输入中的工具反馈、原生回执和账本。[篡改测试](../tests/test_prompt_archive.py)检查被更改又重新计算摘要的历史、被伪造的主动结束、缺少或多余的回执、已拒收的回复和不一致的用量。旧版 4 段、新版 3 段有可复核的轨迹后缀。后者含 2 段中断前的工作。没有封存的不能算作持续经历。纸面文字、模型报告和受信信念变化分开统计。

## 发生了什么联系

**联想。** 两版都得到声档说明和同样的记忆索引。旧版分步查目录、看说明，记录“相同音高在另一房间再现，无法确定是否剪接”。新版在一块内读了说明并用两次 `mem show` 打开合成的 2024 年漏拍经历和 2026 年耳机余音经历。[后续请求](../evidence/cognition/paired/association/new/request-2.json)含两个条目的全文。[显式笔记](../evidence/cognition/paired/association/new/products.json)讨论中断如何让人注意到自己的期待，同时承认自己只读到文字，无法据此确认录音剪接。不能排除索引提示直接诱发了这次回忆。

**复杂比较。** [反馈](../evidence/cognition/paired/problem/new/request-2.json)给出两条生产线的四组原始结果。历史总合格率 A 为 84%，B 为 51%。每类内部 B 都更高。新版按两类各占一半重算得到 60% 与 67.5%，在[笔记](../evidence/cognition/paired/problem/new/products.json)中限定了推断范围，没有据此断言更换生产线会带来改善。后续请求中断。能确认一次对旧偏好的重新评价，不能把它记作新增结构化命题。

**修正。** 准备器首先登记 0.85 概率的 matte 预测，随后将沙箱中内容改为 gloss，实际测量并更新依赖。两版起跑前就已有[同一个失配](../evidence/cognition/paired/revision/seed.json)。matte 从 supported 变为 unknown，gloss 从 unknown 变为 supported。旧版在交接中保留了原因未知。新版查阅材料和帮助后超限。这里没有模型自行建立新信念的证据。对应的真实机制因果链与消融另见 [T08](verification.md) 和 [扩展复核](extended.md)。

**空闲和阅读。** 两边都打开了书架，不能说新版更能自主休息。旧版阅读中已出现有内容的[解释](../evidence/cognition/paired/reading/old/products.json)，将票号在纸上的压痕与甲虫走过的路径联系起来。新版阅读的反馈确实进入下一请求，后续表达未知。

## 怎样计数，哪些比较不能做

评阅在试验后由单一观察者完成，未盲评。规则、逐块标签和证据短语都在 [ratings.json](../evidence/cognition/ratings.json)。检查器验证引用确实存在，不自动评价文学或哲学价值。

| 观察 | 旧版 | 新版 | 解释 |
|---|---:|---:|---|
| 有反馈的下一请求 | 9 | 6 | 均验证前一次回复和回显。只有 8 和 2 个后续响应获接收 |
| 后续内容承接主题 | 8 / 8 | 2 / 2 | 包括查完目录后翻页。未接收的后续没有可评估内容 |
| 用到上一步的具体细节并能在记录中复核 | 4 / 8 | 2 / 2 | 新版只有两段可评估，不适合作显著性或胜率结论 |
| 主动打开记忆 / 联系至少两段经历 | 0 / 0 | 2 / 1 | 单位分别为命令数、含跨经历笔记的情境数 |
| 只查目录 | 4 / 13 | 0 / 7 | 每块信息较少，也可能有价值 |
| 同段内逐字重复 | 0 / 13 | 0 / 7 | 去首尾空白后的脚本相同才计入，不能排除语义重复 |
| 无增量空转 / 明确选择休息 | 0 / 13，0 / 13 | 0 / 7，0 / 7 | 按未带来新资料、引用、记录、判断且未选择休息的窄定义判空转。不能据此证明没有无意义内容 |

## 从干净检出复核

在 `contrib/pisces-h01` 运行。只读检查和导出不连接网络。`--render` 按情境、版本、从 1 开始的调用号选取。`--window`、`--inline` 是后来运行核心的隔离样本，各 4 次，**不计入前面的对照**。

```bash
set -euo pipefail
experiments/check-prompt-study
experiments/check-prompt-study --json
experiments/check-prompt-study --ratings
experiments/check-prompt-study --render association new 2
experiments/check-prompt-study --window 3
experiments/check-prompt-study --inline 4
work=$(mktemp -d)
experiments/export-prompts "$work/view"
unzip -q "$work/view/Pisces-H01-prompts.zip" -d "$work/copy"
(cd "$work/copy" && sha256sum --quiet --strict -c SHA256SUMS)
```

HTML 完全离线，按请求分栏，保留系统和用户边界。源档包含 native 模板、运行模板、完整装配源码及两段 diff。git 版本只读取固定公开对象，需要有完整的 `pisces/h01` 公开谱系。若使用源码压缩包，可加 `--no-source` 读取同样的 33 个实例。浏览器复核另需 Playwright Python 和 Chromium。用普通用户在无外部网络接口的命名空间执行 `experiments/check-prompt-reader "$work/view" --chromium /usr/bin/chromium`。已校验 ZIP、离线全文与 JSON，宽度 320–1440 像素，未发起外网请求。

复跑离线流程时从公开分支取旧版。临时目录必须在仓库外。两臂沿用该次检出的实现，`--offline` 不调用真实模型。若要原样复现历史流程，应同时检出对应的 `7d35495` 作为运行器。现版与当时的应用已不同。

```bash
repo=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
git clone --quiet --no-local --no-checkout "$repo" "$work/old"
git -C "$work/old" checkout --quiet --detach 1be52ec401c31c48bf12b1d33d51b0c9bf9d2ba5
python3 -B tests/reap.py experiments/prompt-study --offline "$work/old" "$work/run"
```

此次真实对照授权已经使用，不得续跑或重用正式身份。下一次需重新授权、指定硬限额和隔离环境。建议在两边使用相同的新接收与空闲时限，平衡先后次序，再单独改变是否呈现记忆索引。加入真正空架的空闲情境、没有共同关键词的跨经历关联、延迟回访和有相反证据的对照，预先规定可见证据和缺失处理后进行盲评。B01–B05 仍是独立的原版与消融研究。
