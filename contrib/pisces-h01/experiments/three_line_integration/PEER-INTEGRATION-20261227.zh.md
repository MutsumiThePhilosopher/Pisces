# Pisces 同行交付整合

发布基线 `642cb1a3af110b8929b8550acb9b9a154aa3170f`。本轮使用同一 Journal、原生工作空间、认知循环与授权入口。交付使用合成输入、现有冻结权重与隔离 CPU。

| 路线 | 合入的来源 | 复验证据 |
|---|---|---|
| 二号 B9H 附件与帮助取证 | 来源 `8767fee143bd3351d2df7d243f6e82946a0f7faf` 与 `4e7c8626f42781343186e97d8b69744946025749`。签名效果审阅前置来自 `a8910114`。在统一候选重放为 `e7190b4d`、`f8ac74f9`。 | 24 项通过，覆盖附件可发现性、原生实际文件读回与同次签名绑定、权限范围、撤回和合成短路。 |
| 三号 H05 选择性复读 | 05:19 交接包 SHA-256 `90268658f0a2f9d2bd014cddf600e2ca8f42811520804f9a25d89fe927ce8b55`。十份包内清单通过，从中保留 161 项复跑源码、权重、协议与前置收据。合入 `3fbc4dc4`。 | 原包和总整合入口各自断网跑通。五项稳定工件逐字节匹配，保留原报告的正反结果。 |
| 四号 R6.2／PersonalState | 来源 `2e540271607341e4931b921975b57e29f270b450`。交接包 SHA-256 匹配、16 项内部摘要正确。现行 `46c41de3` 已吸收实现，七项实现与夹具逐字节一致，两份现行说明保留新增复验。 | 统一候选合成迁移 27/27，冷启动 5/5。实际私有恢复为 `NOT_RUN`。 |

## 结果边界

二号的附件目录只由显式获准的合成 B9 窗口提供，通过既有只读文件工具访问，取证关联同一请求、附件和独立产物。B9H 冻结两臂另从 `7a47999b` 重建，控制臂 `a6848a70bc3d8e095440f6094cd0a085944604fb` 本地回归 9/9，候选臂 `fbef6f6383798deb781f251406ea44d516a2c4ad` 本地回归 10/10。两臂的证据生成器和观察投影逐字节一致。真实模型、B9H 主机发布、租约和计费验收仍为 `NOT_RUN`。原 B9 和 B9C 判定保留。

三号的结果进入 `nc/ni` 研究入口。主评测完成 48/48，较每次复读少 12 次动作。线性与频率近邻对照同为 48/48、180 次动作。条件反转两轮后，在线组 30/48，冻结组 36/48。H05 仍按研究证据使用，实证尚不足以进入正式决策。 [三号原报告](../../../../nc/ni/REPORT-H05-Selective-Observation-v1.zh.md) · [H05 入口](../../../../nc/ni/replay-h05-selective.sh)

四号真实冷恢复仍需要原保管方提供已核验的发生时间映射、具备现行权限的签名 Journal 恢复副本及核验入口。合成回归覆盖已有迁移边界、撤回、当前事实与历史来源区分。正式 A–E／CWM 验收沿原台账。 [四号总整合报告](../personal_state/private_cold/REPORT.zh.md)

## 复跑

在完整 Linux 普通用户工作区运行。H05 复跑需要可用的 bwrap、jq、Python 3.12 以及已有的 NumPy、SciPy、fonttools、Pandas 与 Pillow 依赖。测试使用 NumPy 2.3.5、SciPy 1.17.0、fonttools 4.61.1、Pandas 2.2.3 和 Pillow 13.0.0。

```sh
nc/ni/replay-h05-selective.sh /absolute/new-output /absolute/python3

cd contrib/pisces-h01
export PYTHONPATH=.:tests SHELLM_ENV=local
python3 -B tests/reap.py python3 -B -m unittest -v \
    test_deep_autonomy.B9Readback test_deep_autonomy.WireContract \
    experiments.self_model.b9_flash_paired_trials
bash experiments/personal_state/private_cold/verify.sh
```

二号与四号的复跑使用外层隔离命名空间完成。H05 入口自带同一类型的 Linux 隔离。PS-18 预算窗实验在单独发布的 `1252408c` 保留全部冻结对照及资源记录。 [同次复验日志](peer-integration-20261227-evidence) · [PS-18 中文报告](https://github.com/MutsumiThePhilosopher/Pisces/blob/1252408c97a34843ee527026e3b31361e22e6c80/contrib/pisces-h01/experiments/shared_budget/PS18.zh.md)
