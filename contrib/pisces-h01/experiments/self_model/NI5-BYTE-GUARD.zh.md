# NI-5 固定预测下的字节保护独立复验

交接 ZIP SHA-256 `f4071ea6aef3bb74d88c77087d0171a0f05b8700bbbb1833efd0a293fba448af`。原始清单 152 项以及冷复建的八项稳定签名逐字节匹配。独立脚本核对两环境 120 个逻辑窗口、739 个实际缓存波次与 2,217 个隔离子进程。同一窗口各臂的程序输入、返回值和逻辑访问序列一致。每个对象的常驻占用包括 8 B 描述符并向上对齐到 32 B，总预算 32 KiB。 [三号交接包](https://drive.google.com/file/d/1ez_L04ZxrpHjTKqkyZOGKmbISrewmc-2/view) · [独立复算](ni5-byte-guard-evidence/independent_guard.py)

| 前景读量指标 | 第三方包 | 标准库 |
| --- | ---: | ---: |
| 相对同预测固定权重的字节节省 | +3.73 点 | +5.17 点 |
| 相对同预测固定权重的次数节省 | −15.21 点 | −9.92 点 |
| 相对最强零态的字节节省 | +2.18 点 | +5.30 点 |
| 相对最强零态的次数节省 | −8.54 点 | −4.51 点 |
| 在 32 KiB 下两轴同时可达的事后上界 | +1.79 点 | +5.40 点 |

百分比点按空缓存实际前景量归一化。独立重计从空缓存物理访问集合逐对象计算成本，对每环境 20 个不同请求逐个重算 41 个权重下的最优缓存，最小联合上界在字节权重 0.725 和 0.45。上界使用已结算真值，冻结行为的守卫门和严格联合门均为 `FAIL`。 [冻结评分及上界](ni5-byte-guard-evidence/)

断网结算用时 161.143 秒、CPU 440.619 秒、峰值 74,260 KiB。冻结、预测、结算与核验整段墙钟约 217.9 秒。原始归档解包后再重计，物理运行及结论一致。外部模型、GPU 和新增费用为零。正式 H03、真实服务与七天迁移为 `NOT_RUN`。 [资源账和原始归档校验](ni5-byte-guard-evidence/RAW.sha256)

将原包解到 `source/`，同级创建 `rebuild/`，放置 `verify-offline`。选择原协议的 Python，依次传入 `freeze`、`forecast`、`settle`。独立复算读取 `rebuild/result`，将 `ni5-sparse-calibration-evidence` 加入 `PYTHONPATH`。 [断网复建入口](ni5-byte-guard-evidence/verify-offline) · [原代价核算工具](ni5-sparse-calibration-evidence/independent_costs.py)
