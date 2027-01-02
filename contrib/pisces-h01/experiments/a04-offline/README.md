# Pisces A04/S0 离线回放

在本目录使用 Python 3.11 或更新版本。场景使用合成会议和 SQLite 模拟效果，无需模型、账号或外部工作台。

```sh
python -B -m pisces scenario --output .pisces/reminder
python -B -m unittest discover -s tests
```

每次运行使用新输出目录。场景将原定周三的提醒改到周五，再分别模拟撤回和执行后丢失回执。查看 `.pisces/reminder/summary.json` 的检查项，以及同目录的 `recovery.json` 和 `failures.md`。运行会保留逐案例记录和效果版本。

如果 SQLite 版本不满足出站网关回归测试要求，可以在当前实验目录安装经过修复的二进制驱动。Windows 使用 `.pisces/sqlite-runtime`，Linux 使用 `.pisces/sqlite-runtime-linux`。

```sh
python -m pip install --only-binary=:all: --target .pisces/sqlite-runtime pysqlite3==0.6.2
```

## 原生 Headlong 接续

在 Linux x86-64 上准备 Bash、Git 和 curl。运行器会检查 Headlong 提交与 jq 1.8.1 二进制摘要。

```sh
mkdir -p .pisces/headlong/tools
curl --fail --location --output .pisces/headlong/tools/jq https://github.com/jqlang/jq/releases/download/jq-1.8.1/jq-linux-amd64
printf '%s  %s\n' 020468de7539ce70ef1bceaf7cde2e8c4f2ca6c3afb84642aabc5c97d9fc2a0d .pisces/headlong/tools/jq | sha256sum --check
git clone https://github.com/laude-institute/headlong.git .pisces/headlong/upstream
git -C .pisces/headlong/upstream checkout --detach 5948e8eb9f56a50a0db58ffb427a06090552fd47
python3 -B -m pisces headlong-recovery --output .pisces/headlong-recovery
```

查 `.pisces/headlong-recovery/summary.json`。原实验分别在签出效果前、效果与回执之间、回执之后中断。三种切断点上，持续派发与冷重启各恢复 3/3，仅使用历史文本的对照恢复 0/3。结果的范围是三种合成故障位置，回放使用独立身份和模拟效果。
