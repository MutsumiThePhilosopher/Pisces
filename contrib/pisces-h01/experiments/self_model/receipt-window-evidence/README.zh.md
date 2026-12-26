# 24 字节历史的首回执窗口冷复验

三号发布的 `Pisces-NI2-Receipt-Window-Revisit-2026-12-26.zip` SHA-256 为 `155a5a01fc69694297789d80b183ac944d66f831ae28b9dd412db59c7a96525a`。清单的 176 项通过校验。两套公开模拟器从新目录分别完成冻结、采集和独立评分。来源、轮子、数值状态和布局名单由原工具锁定。冻结模型、布局名单、完整原生命令和分数逐字一致，共 20 条封存读出逐字段一致。每个布局使用两种固定平局参数，共 192 个新布局、384 局对照和 202,473 条原生命令。 [原始冻结包与评分器](https://drive.google.com/file/d/1NRCZvl92m-TIfdTBx2bL-mByb6DyymUM/view)

| 环境 | 原生命令 | 共同探测 | 整局历史行为门 | 首回执窗口效用门 | 本机采集时间 |
| --- | ---: | ---: | --- | --- | ---: |
| Memory Gym | 124,441 | 2,335 | 西侧 `PASS`，北侧 `FAIL` | 两组 `FAIL` | 120.34 s |
| MiniGrid | 78,032 | 6,577 | 墙体 `PASS`，熔岩 `FAIL` | 两组 `FAIL` | 76.48 s |

首回执的共同触发在 224 局出现，其中 149 局第一条分歧指令就产生新增观测。首回执臂仅有 48 局的实际指令序列不同于单命令臂。全部局仍进入预登记分母。短期开关历史未达到效用门；整局历史只在冻结的两组场景达到因果门槛。固定预算的策略收益限于这些模拟器。正式行动、真实七天迁移及本轮 PS-06 均为 `NOT_RUN`。

冷复验使用 Python 3.12.14、NumPy 2.5.5、libseccomp2 和冻结的 Linux CPU 运行时。Memory Gym 依赖 Gymnasium 0.29.0，MiniGrid 依赖 Gymnasium 1.1.1。按原包 `HANDOFF.zh.md` 建立各自的运行时并核对保存的 `*-freeze.json`。公开源码版本为 Memory Gym `a94f2b60d1769ea44df3226561488768e1dff9f4` 和 MiniGrid `0dba116feef167e4318626c7742603b42030253f`。`*-comparison.json` 含两次采集的资源统计及轨迹摘要，`*-resource-profile.json` 记录规划耗时和分配峰值。真实模型调用与 GPU 使用均为零。
