"""Readable demonstration of the typed synthetic R1 prototype.

This runs actual local component code, not an actual persona, language model,
account, user channel or external tool. Hidden simulated answers are not
printed until a verified mock response appears.
"""
import argparse,json
from .pilot_dev import evaluate, _gen, SCENARIOS, SEEDS

def demo(seed,scenario,json_mode=False):
    w=_gen(seed,scenario)
    row=evaluate(seed,scenario,"B4")
    if json_mode:
        print(json.dumps(row,ensure_ascii=False,indent=2));return row
    print("Pisces Care / 隔离合成演示：不连接真实用户或账号")
    print("当前没有用户任务指令；以下为已授权的合成事件。")
    for event in w["events"]:
        if event.ref in w["allowed"]:
            print(f"t={event.at:02d} 观察 {event.key}: {event.value if event.value is not None else '未知'}")
    for event in row["concern_events"]:
        if event["kind"]=="observe":
            print(f"t={event['at']:02d} 形成内部关切，支持证据 {len(event['opportunity']['refs'])} 条")
        elif event["kind"]=="activate":
            print(f"t={event['at']:02d} 原生注意力竞争选中关切")
        elif event["kind"]=="feedback":
            print(f"t={event['at']:02d} 关切反馈：{event['outcome']}")
    for message in row["synthetic_messages"]:
        print("实际模拟询问：",message["question"])
        print("实际模拟回复：",message["response"] if message["response"] is not None else "无回复，保持未知")
    for event in row["action_events"]:
        if event["kind"]=="accepted":
            print("执行已获许可的模拟操作：",event["operation"],"虚拟成本",event["cost"])
        else:
            print("独立结果核验：",event["kind"],"-",event["reason"])
    if not row["action_events"]:
        print("没有获准且有益的行动；保持安静。")
    print("实际询问：",row["actual_asks"],"；独立核验帮助：",row["verified_help"])
    print("正式实例、模型 API、真实私人数据和现实行动均未运行。")
    return row

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    p.add_argument("--scenario",choices=SCENARIOS,default="ask_obstacle")
    p.add_argument("--json",action="store_true")
    args=p.parse_args();demo(args.seed,args.scenario,args.json)
