# H01 图示架构：认知回流验收

这一版接上「工作空间中读到的经历 → 模型提出判断 → 已完成行动提交判断 → 下一次回忆」。它继承图示版的调度、工作空间和记忆机制。

- 编译器只把完整露出的 workset 文字列为可引用材料。身体状态、预测包装、截断文本、未入选材料和仅可看到 ID 的材料不在此列。
- Monolith 用现有 `continuity keep` 的 impression 字段，提出带支持或反证的暂定判断。提交核对当前线程版本、计算会话、原始呈现记录、可见范围、来源的当前版本，以及绑定于该计算的成功行动回执。模型文字不会自行写入事实表。
- 请求期间若引用的经历被替换，允许记录结算，但输出失去执行资格。派生判断在来源实质变更后退出当前召回和工作空间；明确加入新版来源后可以重新参与。旧判断和来源仍在签名日志里。
- 原生 Host 在外层没有网络镜像时，可使用自己的本地预算镜像；任意外层镜像或外部适配器仍被拒绝。默认运行路径不启用新机制。

## 验收层级

1. `test_image_provider_wire`：调用真实 Codex AppRPC 和 DeepSeek 适配器，分别接离线 stdio/HTTP 对端，核对同一证据在两种真实请求格式中出现，并分别结算用量。终止不明时阻止第二后端请求。
2. `test_image_feedback`：使用 Gateway、真实 Job 提议校验、签名工作集及可重放日志；行动完成记录是测试夹具，不启动 shell。覆盖错误回执、未呈现的引用、重复提交、来源更正、处理中来源更正、后续输入读回修订。
3. `test_cognition_image_loop` 中的三项 `test_feedback_*`：通过原生 Host、shellm 和隔离 worker 验收同样的回路。执行环境不支持 bwrap 时，测试只在看到精确的诊断后跳过。合并前在支持 user/network namespace 的隔离 Linux 运行严格模式：

   ```sh
   cd contrib/pisces-h01
   H01_STRICT_NATIVE=1 PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_cognition_image_loop test_image_feedback test_image_provider_wire test_counterevidence_replay
   ```

## 下一道门槛

独立合成身份与预先核定的调用额度。先在原生 worker 环境跑严格测试，再在隔离试验中用真实 Terra、DeepSeek 观察：给同样的当前输入、替换一条可核对的过去经历，回复或动作是否相应变化，改后的判断能否影响后续回合。两边分别保存实际输入长度、用量、动作回执以及可回滚的工作集修订。不使用用户会话或生产身份。

本版本未启用外部适配器、未调用真实模型，也没有声称完成真实模型对共享 512K 的使用或把暂定印象晋升为权威世界信念。
