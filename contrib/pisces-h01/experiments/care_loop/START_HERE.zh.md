# Pisces C 系列：独立研究原型使用入口

本包仅用于固定 H01 基线的隔离研究。它不是可以上线充当真实个人照料者的版本。

1. 在临时/独立的公开 Pisces 源码副本中检出
   `3ec8497a52c09b352f122e67949d5ef7a7fe7b59`。将本包
   `contrib/pisces-h01/experiments/` 的研究目录放入该副本；
   不要覆盖正式身份目录或启动真实账号。
2. 从 `contrib/pisces-h01` 执行下面命令。
3. 先阅读 `care_loop/CARE_ACCEPTANCE.md`、`PUBLIC_BRANCH.zh.md`、
   `HARNESS.md`、`HARNESS_INDEPENDENT_AUDIT.md`。包含对话标注的资料不属于公开分支。

```sh
PYTHONPATH=. python -m experiments.care_loop.harness --synthetic demo
# 上一个命令输出 journal 路径；只读重放：
PYTHONPATH=. python -m experiments.care_loop.harness --synthetic replay --journal /path/to/synthetic-journal.jsonl
PYTHONPATH=. python -m unittest experiments.care_loop.test_harness -v
PYTHONPATH=. python -m unittest experiments.care_loop.test_harness_recovery_audit -v
```

原型通过结构化合成历史、独立效果验证和实际原生 selector 演示主动询问、
已许可帮助、无当前指令的行动、拒绝与撤销。独立强结构化基线同样可达
成这些有限目标，复杂模型增益仍未建立。真实自然语言、实际个体档案、
真实用户受益及生产安全门槛未达标。原生候选仅在独立测试副本验证，
默认关闭；补丁不得直接安装到正式系统。

若想让她认识真实用户，请先明确授权具体聊天档案/消息范围/时间、
只读与保留/清理规则、可给模型的字段和处理地点；若是外部模型，
需另外明确数据流和预算。当前没有读取任何真实私人档案或启用模型。

下一阶段真实个人初始建模及独立时序评估设计见
`PERSONAL_MODEL_NEXT.zh.md`，仅计划，未读取个人档案。

## R5 最终推荐入口：强化日志模式

从固定源码树 `contrib/pisces-h01` 运行：

```sh
python -m experiments.care_loop.harness_safe_cli --synthetic demo
# 读取打印的路径、记录数和摘要，保存于独立可信位置；只读回放：
python -m experiments.care_loop.harness_safe_cli --synthetic replay --root /tmp/<printed-root> --count <printed-count> --digest <printed-digest>
```

见 `HARNESS_SAFE_CLI.md`。旧入口保留用于历史对照。原生候选的两个增量补丁
与本入口无关，绝不自动安装至正式系统。435项整体回归、14项安全模式专项测试
（含重叠）、11项独立原生候选测试见报告附录。
