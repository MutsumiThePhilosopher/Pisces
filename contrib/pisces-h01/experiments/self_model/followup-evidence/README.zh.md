# C、E、NI-5 与 PS-06 的后续复验

二号 C、E 使用总整合 `7076d41f7802c4a599b68eeea6c96b1da7836db0` 的原生执行。三号 NI-5 使用包内冻结的 `e254a60b4fdf692c7c6f309805e46c52f8667d95` 发布树；181 个锁定源码对象也逐个匹配 `7076d41`。三号 PS-06 使用包内公开种子生成合成世界。四份 SHA-256 清单全部核对通过。

- C 的四臂独立评分与二号逐项一致。旧签名重放保持原任务暂停，独立任务仍写入并经独立读回。关闭重复唤醒判定后，多一次替身请求和一次原任务写入，方向仍为西。新签名可触发重新查验，矛盾读数使端侧结果转为东。正式 C 为 `NOT_RUN`。 [C 原测试与评分器](https://drive.google.com/file/d/11CeH-1p5M5eFgsRVEoVcUM7OOzQRkXT2/view)
- E 的实际本机 PTY 连续读回 128 次焦点变化，第 129 次触发显式缺口。两个对照均阻止旧坐标并在重读后得到一次独立端侧送达。与二号结果对比时仅排除本机测定的入账毫秒数，其他字段逐项一致。正式 E 为 `NOT_RUN`。 [E 原测试与评分器](https://drive.google.com/file/d/1O_5kmxI3SQAz7UIrDZiAWkhsbvx2uf3J/view)
- NI-5 冷验匹配 576 个概率值及 12 个审计案例。两个有效评分、两个工件不一致的回退回执和六个权限边界内被抑制的迟到评分均复现。冻结案例的继续使用受同一授权、期限和所有者控制。原生动作及外部模型调用均为零。 [NI-5 冻结发布与验收](https://drive.google.com/file/d/1TqC6nNBUU8Ozy0sDK1mKXpuilWQxOCz-/view)
- PS-06 冷复建 1,024 个合成世界，16 个确定性文件、64 条封存读出的稳定指纹及独立分数匹配。后验择序相对原贪心的增益门通过 3/8，继续推演与工作态干预通过 8/8，独立循环保持 `FAIL`。精确展开逐题一致，完整稠密解码准确率更高。正式行动、CWM 和七天迁移为 `NOT_RUN`。 [PS-06 冻结代码与评分器](https://drive.google.com/file/d/1QoGYNKj4oLobRZiC1IsplHfuqmmLIGme/view)

复跑用 Linux CPU 和 Python 3.12.14。C、E 使用已有本机 Bash、Unix 套接字和离线响应夹具。NI-5、PS-06 使用 NumPy 2.3.5、libseccomp2 和冻结数值工件。各包内 `README.zh.md` 或 `HANDOFF.zh.md` 含运行和独立计分命令。发布目录保存冷复验摘要和可比较的输出；原始轨迹均从上述公开或合成输入重建。
