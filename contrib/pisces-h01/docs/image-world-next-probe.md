# 世界反馈如何改变下一个观察

这组匹配试验让 H01 从已完成的合成推理接收一条结构化预测。在真实观察之前，测试驱动用原有预测入口把它提交到世界日志，另外在实验日志里关联了该次计算。观察由另一个仪器写入测试文件和原有探针产生，模型不能写测量结果。三组后续用户输入保持一致。

| 实际情况 | 工作空间 | 选择的下一台虚拟仪器 |
| --- | --- | --- |
| 结果匹配 | 有出处的确认 | secondary |
| 实测反证 | 有出处的预测误差 | crosscheck |
| 没观察到 | 覆盖缺口，无计分 | coverage_scan |

H01 现在能呈现「预测命中」卡片，依赖当前裁决记录。没有独立观察的「确认」不使用这张卡，非关联的迟来记录不会撤销正确匹配。试验中的模型由离线脚本代替，下一步只到观察提议，不触发读写执行器，不能据此推断真实模型会自主提出同样的探针。

在独立工作树中运行：

    cd contrib/pisces-h01
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_image_next_probe test_image_world_feedback

长历史诊断：另起原始 Codex a9adc19 工作树，复跑 test_native_history.PairedWindow.test_long_native_history_and_scoped_activity_on_real_interruption，仅采集实际适配器的请求字节、段序、rollover 和测试工具回执的长度／错误。原始回归的 27,602 字节发生在同一段、无 rollover；八条工具回执都是 bwrap 创建网络命名空间失败，标准输出为零。测试本来依赖每个工具约 8.8 KiB 的标准输出填充历史。这个复现不足以测出真实 512K 上限，应在支持隔离的宿主重跑原生用例；没有调整沙盒条件。
