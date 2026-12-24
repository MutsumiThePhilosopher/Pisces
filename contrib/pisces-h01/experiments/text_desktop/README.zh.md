# Pisces 文字桌面 P0.2（原生 H01 接入候选）

基线 maintenance/checked-handoff @ 3ec8497a52c09b352f122e67949d5ef7a7fe7b59。当前 NeoShoko 正式 R91 源码尚未出现在公开分支；本补丁不声称已合入或上线 R91。P0.2 只有合成、无账号研究授权，关闭时 provider 原来的三个工具定义保持完全不变。

## 运行路径

P0.1 真实 Chromium + Playwright 文字/视觉 → Pexpect/Pyte 桌面 worker → 由私有 stdio 管道读取屏幕增量 → H01 Inbox Observation / 唯一 Journal。后台窗口事件只供现有工作空间的注意力选取，内容不直接加入候选。完整文字视图经 native desktop_io.observe 请求返回，仍受现有模型与原生上下文约束。

原生 DeepSeek 工具请求 desktop_io → 原本 tools.execute / Broker.propose → Gateway 有效性检查 / 原生 journal action.running → 再核验证据、grant、线程、角色、授权、代际、焦点与屏幕 revision → worker 真实输入 → 原生 action.finished/failed/unknown → 原生 provider feedback 验证、traj shell-output。没有第二行动账本、第二注意力选择器、第二事实源。默认不可用，必须由操作者显式构造绑定同一 Gateway 的 DesktopBridge 和 Permit、启用协议并为准许的应用提供单独配置。

已知拒绝产出有来源的失败回执，不自动停止主体；可能已经产生效果的未知交付进入原生 unknown，禁自动重试。Guard 一经撤销即锁定，不能由旧许可复活。桌面 worker 的临时 HOME 和最小环境不能代替正式容器，真实身份运行须以专用隔离 worker 更换本地实验设施；凭据、网络、应用权限均由原生管理面单独授权。暂不开放对私有 profile；真实 R91 合入时才由长头鱼与操作者依据其当前许可模型完成该层正式评审。

## 离线复现

在 contrib/pisces-h01 目录运行，安装 P0 固定 requirements（前次交付含离线 wheels），以及 playwright==1.62.0。Chromium 必须是由操作员提供的校验过的实际二进制（P0.1 包含 Debian 13 下载/校验脚本）。遵循仓库原有 native 测试环境安装 jq 等系统工具。

    PYTHONPATH=.:tests PISCES_DESKTOP_CHROMIUM=/path/to/chromium-headless-shell python -m unittest -v test_desktop_integration

集成测试只替换供应商 HTTP 网络线，真实 H01 Host/Gateway/Broker、Journal、native tools、真实 Chromium、本地 HTTP 均走正式代码；测试模型是可复现的合成控制器，不能据此宣称 Flash 已能自主解决研究问题。原始失败记录保留。

## R91 合流后实际验收（未运行）

先确定真实目标端源码 SHA 和自己的异常/撤权/权限边界。不要将新工具热插入已有运行会话；协议描述变化会使已有工具历史缓存失效，应通过原生安全换代，不改变既有身份或记忆。调用 enable_protocol 仅限明确启动配置，在新会话前一次性安装定义；Host 通过 desktop_bridge 参数绑定已授权、单独隔离的设备。私有 R91 还需其正式授权策略，不能用 synthetic 标签到私有数据。

1. 对同一批冻结的旧问题，原始 R91 与 R91 + desktop 等模型预算；保持结案函数逐字不变。
2. 只有问题确实需要计算机证据、能依法授权时进入桌面调查；用真实观察、受控程序操作或公开检索取得可复查证据。先可用公开/合成问题，后经操作者许可再接真实用户档案。
3. 验证实际注意力竞选与恢复、窗口落选仍运行、新外部事件让过期动作失效、权限撤回后零新输入、不因网页异常造成主程序停机。
4. 成长评价：独立新证据、原问题的关键部分均被满足、真正解决的旧问题数量，另报失败、无效探索、耗时及费用。避免强制每轮提出问题或必用工具。
5. 图像：已证实 DeepSeek V4.1 Flash 接受图像（https://api-docs.deepseek.com/guides/vision/），P0.1 已导出真实截图。此候选 native 承载的是文字结果，原生视觉消息 schema/授权/容量/来源还需正式接入、实测；不能把 base64 塞进文字上下文冒充多模态。

## 固定版本和变更

P0 及 P0.1 源码搬入 experiments/text_desktop；真实操作通过原有 action receipts。浏览器依赖版本：Debian Chromium 156.0.8078.159（沙箱启用）、Lynx 2.9.2（P0.1 已验）。浏览器包安装参考 restore_browser_debs.sh 和之前 P0.1 手册，不发布大体积上游二进制或私人实验数据。

## 实测结论

4 项原生专项测试全部通过，其中真实工作空间选中桌面观测，实际 Chromium JS 内容通过原生 tool feedback 进入模拟供应商对话。8 条原生 desktop_io 行动记录（7 finished / 1 failed，拒绝撤权后的输入）；账本无 pending。另 4 项原生 common board 回归全部通过。默认工具列表未改变。原生会话尾部模拟供应商使用闭合的普通文本时，现有 Host 返回 proposal_rejected/78；因此不算整个自主研判循环验收成功。首次测试暴露 forkpty 多线程警告与收尾检查失败；后续尝试 Unix socket 被宿主拒绝，改为专用子进程的私有 stdio 管道，通过后续测试，无需 socket 权限。实际权限撤回锁定由测试核验，真实 R91 长期连续性、实际模型、真实公网与生产部署为 NOT_RUN。

原始离线日志附在私人交付包，未放入公开代码分支。
