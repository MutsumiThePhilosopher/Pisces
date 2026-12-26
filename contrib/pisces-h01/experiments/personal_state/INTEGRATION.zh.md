# 四号成果的总整合复验

四号的 PS-03、PS-10、PS-13、PS-15 和 PS-24 从源提交 `bec51db0944f6ed56d0aabc584d30f2e5113ab00` 接入总整合。共享 ZIP SHA-256 为 `eeaf7f80b649677937c8ea9c04c40ef7873d0045310fe0096c9c0b84e18931cc`，补丁和包内清单均校验通过。

本轮导入的运行源码与四号 Git 树一致，通过既有 `care_reviews` 传入同一个 H03 工作空间，读取现有 Journal、Inbox、CWM 合成文件证据和 H03 工作集。投影可从当前来源修订状态，恢复时只接续同坐标的原有事实，关切仍要通过当前授权代次的 Care 审查。已拒绝或已完成的关切保持静默。新机制只提供审查候选，实际动作、独立读回与收益仍由各自的验收路径判定。

合成研究入口的发布提交为 `bd85b524836bad176a8ccaf1ec5d893d44592fbb`。冷复跑从同一运行源码的 `0d8b10957fda36436f726cffdbb15c5f55e1b9a3` 开始，两者差异限于移除公开仓库中的私有协作文档链接。四号本地状态副本继续在共享看板协作，仓库保留冻结试验、原始合成记录及研究说明。

## 复建

需要 Linux、Python 3.12 和现有 Headlong 本地工具。用新检出与新输出目录运行四号已有复验入口。

```sh
PYTHONHASHSEED=0 bash contrib/pisces-h01/experiments/personal_state/verify.sh /absolute/path/to/new-evidence
cmp /absolute/path/to/new-evidence/results.json contrib/pisces-h01/experiments/personal_state/evidence/results.json
cmp /absolute/path/to/new-evidence/effects.json contrib/pisces-h01/experiments/personal_state/evidence/effects.json
```

原面板包含 8 个冻结世界和 7 个干预组，共 56 个合成身份。最长七天是夹具虚拟时钟推进，用于核对旧状态、迟到与静默。正式七天实验、真实任务收益、真实模型评估及私人 CWM 接入仍为 `NOT_RUN`。 [四号中文报告](REPORT.zh.md) · [接口与权限](HANDOFF.zh.md)

## 冷复验结果

20 项原生回归全部通过。完整臂 31/31，关切两次入选同一 H03 工作空间，终态后的错误呈现为零。关闭关切广播时状态检查仍为 31/31，入选降为零。交换长期历史与完整臂同分，保留这项负结果。两份评分与四号交付逐字一致，分别为 `c9d47c9d535ea3ac85e6b2d5c33d51c42196e02b5da59dce06ddbc7d96a44811` 和 `835de2acb42422684d70edb69f6a1bf2f2a1e98a086de926a1e0a42e9664ff5a`。

既有动作兼容夹具的两次独立帮助读回及拒绝静默保持原结果。完整组入选两次只证明关切能够竞争注意，四号机制的实际行动收益仍为 `NOT_RUN`。 [冷复验原始记录与账本](evidence/integration-cold/)
