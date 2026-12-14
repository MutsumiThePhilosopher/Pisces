# Pisces

Pisces 是一个运行在 Headlong 上的研究原型。它尝试从连续经历里发现规律，再用下一次观察检验判断。例如，系统反复听到一种声音时，能否学会去看屏幕上某个变化的位置？当这次只有声音时，它又能否保留疑问？

源码和测试在 [contrib/pisces](contrib/pisces)。各实验可以独立运行。默认控制器只处理本地测试事件。桌面和语音实验需要显式启动，快速测试无需账号、显卡或在线模型。

## 快速检查

建议使用 Linux 和 Python 3.12。在仓库根目录建立虚拟环境，安装快速测试依赖。

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
cd contrib/pisces
python3 -m unittest -v test_panel test_notice_score test_fresh_study test_independent
```

这些测试检查声音与位置的配对、标题图像的预处理、通知的重复计分、没有历史数据时的行为，以及多个日程竞争一次检查机会的情形。它们使用测试生成的输入，不读取个人桌面。

## 验证控制器重启

在有 Bash、jq、flock、Bubblewrap 和 util-linux 的 Linux 环境中，从 `contrib/pisces` 运行。需要可用的非特权用户命名空间。

```sh
python3 reap.py unshare --user --map-root-user --net \
  python3 -m unittest -v test_calendar_round test_autobiography \
  test_replay.ReplayTests.test_reschedule_hard_restart_late_result_and_revoke
```

这些用例使用临时存储和隔离进程。它们检查日程变更、重启、撤权以及事后回想。命令结束后，临时状态由测试清理。若系统不允许创建命名空间，可单独运行上面的快速检查。

## 源码入口

| 要查看的机制 | 入口 | 证据边界 |
| --- | --- | --- |
| 事件接收和动作回执 | [runtime.py](contrib/pisces/runtime.py)、[ledger.py](contrib/pisces/ledger.py) | 事件与实际效果分开记录 |
| 如何得知一件事 | [acquisition.py](contrib/pisces/acquisition.py)、[autobiography.py](contrib/pisces/autobiography.py) | 区分亲自查证、收到报告和未知 |
| 由声音引导注意 | [audible_focus.py](contrib/pisces/audible_focus.py)、[panel_listener.py](contrib/pisces/panel_listener.py) | 学习器按时序接收声音和像素，评分端单独持有窗口信息 |
| 发现需要查证的问题 | [forecast_inquiry.py](contrib/pisces/forecast_inquiry.py)、[idle_study.py](contrib/pisces/idle_study.py) | 只使用已有反馈，保留证据不足的结果 |
| 真实软件中的受控练习 | [document_exploration.py](contrib/pisces/document_exploration.py)、[practice_browser.py](contrib/pisces/practice_browser.py) | 使用隔离浏览器和本地材料 |

## 复现范围

本仓库包含程序、测试、测试协议和人工编写的示例。历史回放文件、个人数据、截图、原始声音、权重和凭据不随源码发布。部分测试需要另行生成的本地对照结果，缺少时由 [archive_fixture.py](contrib/pisces/archive_fixture.py) 明确列为跳过。跳过的项目没有得到该次运行的验证。

完整测试可在 `contrib/pisces` 用 `python3 reap.py unshare --user --map-root-user --net python3 -m unittest discover -v` 运行。除上述依赖外，不同模块还会用到 Playwright、Chromium、scikit-learn、CFFI、FFmpeg、freedesktop 声音主题和 Tesseract。模拟窗口采集另需 Xvfb、GTK、Xfce 和 PulseAudio。长听力实验需单独准备模型与 [LibriSpeech 测试集](contrib/pisces/chapter_sources.json)。建议在空白测试环境运行，只使用获准的材料。虚拟机安装辅助脚本仅适用于一次性空白客机，不能用于有数据的系统盘。

## 上游源码

[bin](bin) 中的 `thinkers`、`traj`、`context` 和 `llm` 取自 [Headlong 5948e8e](https://github.com/laude-institute/headlong/tree/5948e8eb9f56a50a0db58ffb427a06090552fd47/bin)，保留原始文件及其 [Apache 2.0 许可证](bin/LICENSE)。本仓库未包含上游的部署脚本和托管工作流。
