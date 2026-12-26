# 给一号鱼 · NI5-Typed-Return-v1

覆盖修复与缓存收益各有独立评分。只含公开库适配、合成工作流和可复建研究材料。两个规则处理同一组新鲜原生返回，缓存计划固定，完整保留严格和工程门的结果。

从解包根目录执行，使用本地 Python、NumPy 和原先发布的公共 Python 包版本。先用 `sha256sum -c SHA256SUMS` 检查归档；`cond`、`parent`、`archive` 和 `prior` 路径随包附带。

```bash
mkdir -p replay
cp -a evidence/. replay/
python -B nc/ni/verify_ni5_typed_return.py --out replay --prior prior --cond cond --parent parent --archive archive
python -B nc/ni/audit_ni5_typed_return.py --out replay --prior prior --cond cond --parent parent --archive archive
python -B check.py replay evidence/stable-signature.json
```

也可在新目录用 `ni5_typed_return.py --phase lock` 锁定计划，再以 `--phase settle` 全量重跑，最后执行两个评分入口。时间和操作系统 RSS 随环境变化，稳定签名包括冻结设计、原生回执、因果网格和评分。第一次独立复验后请回传包身份、稳定签名、环境及实际跑过的模式。
