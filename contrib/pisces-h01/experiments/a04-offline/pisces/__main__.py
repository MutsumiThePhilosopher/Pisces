"""Command line interface for Pisces."""

import argparse
from pathlib import Path
import sys

from .control import Control
from .host import output, serve
from .runtime import open_runtime


def main():
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m pisces", description="Pisces A04 S0")
    parser.add_argument("--data", type=Path, default=Path(".pisces") / "local", help="本地运行状态目录")
    commands = parser.add_subparsers(dest="command", required=True)
    host = commands.add_parser("host", help="从 stdin 接收 UTF-8 JSONL")
    host.add_argument("--chatgpt-calls", type=int, default=0, help="本进程显式允许的合成咨询次数")
    host.add_argument("--model", help="Codex 提供的模型名称")
    control = commands.add_parser("control", help="独立控制宿主")
    control.add_argument("operation", choices=["status", "pause", "resume", "revoke", "terminate",
                                               "normal", "low", "critical"])
    commands.add_parser("status", help="读取本地状态并核对回执")
    preflight = commands.add_parser("preflight", help="写入真机预检及版本清单")
    preflight.add_argument("--output", type=Path, required=True)
    preflight.add_argument("--model-probe", type=Path, help="引用已经完成的 RWKV 预检")
    pilot = commands.add_parser("pilot", help="运行隔离、可复算的 S0 短时验证")
    pilot.add_argument("--output", type=Path, required=True)
    pilot.add_argument("--samples", type=int, default=40)
    pilot.add_argument("--interval", type=float, default=0)
    scenario = commands.add_parser("scenario", help="回放 A02 第 30 节的合成提醒案例")
    scenario.add_argument("--output", type=Path, required=True)
    probe = commands.add_parser("backend-probe", help="check a local RWKV-7 backend across process restart")
    probe.add_argument("--weights", type=Path, required=True)
    probe.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    probe.add_argument("--threads", type=int, default=4)
    probe.add_argument("--output", type=Path, required=True)
    gateway = commands.add_parser("gateway-pilot", help="核对 A04 隔离网关签出、效果和回执")
    gateway.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("headlong-replay", help="运行 Headlong 原生派发的无模型回放")
    replay.add_argument("--output", type=Path, required=True)
    cognition = commands.add_parser("headlong-cognition", help="运行 Headlong 的合成会议确认案例")
    cognition.add_argument("--output", type=Path, required=True)
    cognition.add_argument("--chatgpt", action="store_true", help="允许一条合成推理请求走现有 ChatGPT 登录")
    mechanisms = commands.add_parser("headlong-mechanisms", help="用同一轨迹逐项替换 Headlong 的三个机制")
    mechanisms.add_argument("--output", type=Path, required=True)
    forecast = commands.add_parser("headlong-forecast", help="对照规则预测与回执校准的影子预测")
    forecast.add_argument("--output", type=Path, required=True)
    planning = commands.add_parser("headlong-planning", help="验证查证与直接行动的两步反事实")
    planning.add_argument("--output", type=Path, required=True)
    attention = commands.add_parser("headlong-attention", help="核对前史、资源与定时唤醒的真实选择")
    attention.add_argument("--output", type=Path, required=True)
    experience = commands.add_parser("headlong-experience", help="核对受控反馈、经验反转和回滚")
    experience.add_argument("--output", type=Path, required=True)
    quiet = commands.add_parser("headlong-quiet", help="验证安静期的原生自主唤醒")
    quiet.add_argument("--output", type=Path, required=True)
    recovery = commands.add_parser("headlong-recovery", help="对照持续运行、冷重启和历史文本")
    recovery.add_argument("--output", type=Path, required=True)
    impression = commands.add_parser("headlong-impression", help="运行禁读原文和源码的本机先导")
    impression.add_argument("--output", type=Path, required=True)
    impression.add_argument("--audio", action="store_true", help="使用 Windows 本机合成和识别短语音")
    args = parser.parse_args()
    try:
        if args.command == "control":
            broker = Control(args.data)
            output(broker.status() if args.operation == "status" else broker.change(args.operation))
        elif args.command == "preflight":
            from .evidence import preflight_report
            output(preflight_report(args.output, args.model_probe))
        elif args.command == "pilot":
            from .evidence import pilot_report
            if not 1 <= args.samples <= 1_000_000 or not 0 <= args.interval <= 300:
                parser.error("samples 或 interval 超出支持范围")
            result = pilot_report(args.output, args.samples, args.interval)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "scenario":
            from .scenario import scenario_report
            result = scenario_report(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-impression":
            from .headlong_impression_replay import run_impression
            result = run_impression(args.output, audio=args.audio)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command in ("headlong-quiet", "headlong-recovery"):
            from .headlong_activity_replay import run_quiet, run_recovery
            result = (run_quiet if args.command == "headlong-quiet" else run_recovery)(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-experience":
            from .headlong_experience_replay import run_experience
            result = run_experience(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-attention":
            from .headlong_attention_replay import run_attention
            result = run_attention(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-planning":
            from .headlong_planning_replay import run_planning
            result = run_planning(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-forecast":
            from .headlong_forecast_replay import run_forecast
            result = run_forecast(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-mechanisms":
            from .headlong_mechanism_replay import run_mechanisms
            result = run_mechanisms(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-cognition":
            from .headlong_cognition_replay import run_cognition
            result = run_cognition(args.output, chatgpt=args.chatgpt)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "headlong-replay":
            from .headlong_replay import run_replay
            result = run_replay(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "gateway-pilot":
            from .a04_pilot import gateway_report
            result = gateway_report(args.output)
            output(result)
            if not result["passed"]:
                return 1
        elif args.command == "backend-probe":
            from .model_probe import run_probe
            if not 1 <= args.threads <= 32:
                parser.error("--threads must be in 1..32")
            result = run_probe(args.output, args.weights, args.device, args.threads)
            output(result)
            if not result["passed"]:
                return 1
        else:
            with open_runtime(args.data) as runtime:
                if args.command == "status":
                    output(runtime.status())
                else:
                    if not 0 <= args.chatgpt_calls <= 100:
                        parser.error("--chatgpt-calls 须在 0 至 100 之间")
                    serve(runtime, args.chatgpt_calls, args.model)
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
