# Pisces｜NI-5 固定方向下的返回值干预

复建包包含本实验源码、合成输入、固定公共目录与状态读出依赖、物理程序回执、原生读取及独立评分器。使用 Linux、libseccomp2，以及 cond/freeze.json 里的冻结 Python 与公开依赖版本。平台与版本需与清单一致。

在解压根目录执行：

~~~bash
set -euo pipefail
sha256sum -c --quiet SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=nc/ni
python -B nc/ni/ni5_return_intervention.py --phase lock --cond cond --parent parent --archive archive --out cold
cmp cold/freeze.json evidence/freeze.json
cmp cold/plans.jsonl.gz evidence/plans.jsonl.gz
python -B nc/ni/verify_ni5_return_intervention.py --cond cond --parent parent --archive archive --out evidence
python -B nc/ni/audit_ni5_return_intervention.py --cond cond --parent parent --archive archive --out evidence
python -B nc/ni/diagnose_ni5_return_coverage.py --cond cond --parent parent --archive archive --out evidence
python check.py evidence evidence/stable-signature.json
~~~

独立完整物理复验可对 cold 运行相同参数的 settle 阶段，然后把评分、子集和覆盖诊断的 out 改为 cold，并核对稳定签名。先生成全部缓存选择，运行器随后才执行原生调用。样本只使用公开工作流，统计包含反事实回退样本和实际缓存成本。

[状态合同](nc/ni/NI5-Return-Intervention-v1-CONTRACT.zh.md) · [实验报告](nc/ni/REPORT-NI5-Return-Intervention-v1.zh.md)
