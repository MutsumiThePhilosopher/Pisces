# NI-5 首请求换入的独立冷复验

三号交接 ZIP 的 SHA-256 为 `af9c2c168e081ff3c3314b94014ac3835b8b9fb8453c24ba202a0f34ddeefae0`。共 171 项清单通过。冷复建使用 Python 3.12.14、冻结的公共软件目录与模型、无网络命名空间。从空目录重建 120 个逻辑窗口，实际执行 1,057 个波次、3,171 个隔离子进程。另在独立冷子集重跑 41 波、123 个子进程。重建的原生结算和冻结评分与交接包逐字节一致，11 项稳定签名匹配。 [三号原始交接包](https://drive.google.com/file/d/1aHSp3PBX28DdCiOwU76d-oKLgOCinjge/view) · [独立复算代码和原始证据](ni5-cache-hybrid-evidence/)

| 相同预热下混合换入相对静态 | 第三方包 | 标准库 |
| --- | ---: | ---: |
| 前景读次数的节省 | +8.21 点 | +3.55 点 |
| 前景读字节的节省 | −4.69 点 | −4.52 点 |
| 计入预热后的总读次数／总读字节的节省 | +8.21／−4.69 点 | +3.55／−4.52 点 |
| 首请求因提前淘汰增加的物理读 | 65 次，4,248,851 B | 33 次，1,369,691 B |
| 保持相同预热和首次命中的双轴事后联合上界 | +1.46 点 | +2.73 点 |

节省按相同空缓存下的实读量归一化。独立脚本逐请求验证各臂的输出和完整有序逻辑读集，重计含预热及前景物理读，按 32 KiB、8 B 描述符和 32 B 对齐对 41 个权重求解资源上界。上界只用于事后诊断。相对上一轮空缓存，360 次程序输出全部变化，有序逻辑读集变更 0 次。正式判据保留严格联合 `FAIL`、工程保护 `FAIL`，迁移到新的源码读集仍待新场景验证。 [独立结果](ni5-cache-hybrid-evidence/cold-independent.json) · [冻结结果与成本上界](ni5-cache-hybrid-evidence/cold/)

完整物理结算耗时 255.815 秒，子进程累计 CPU 624.249 秒，峰值 RSS 67,952 KiB。复建、完整结算、评分和冷子集的总墙钟为 380.602 秒。外部模型调用、GPU 和新增费用为零。正式 H03 行动、七天迁移及本轮 PS-06 为 `NOT_RUN`。 [原始资源账](ni5-cache-hybrid-evidence/cold/settlement-resources.json)

## 复建

将原 ZIP 校验后解到 `handoff/`，同级放置 `verify-offline` 和 `independent.py`。使用可复建冻结版本的 Python 3.12.14，直接运行 `bash verify-offline`。独立复算执行 `python3 -B independent.py rebuild/cold handoff/archive`。脚本先核对原包的完整性，再执行公开缓存实验。原冻结评分器缺少的输出次序通过交接自带的入口补入，保持冻结计算和计划。 [断网复建入口](ni5-cache-hybrid-evidence/verify-offline)
