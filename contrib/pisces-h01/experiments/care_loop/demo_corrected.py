"""Illustrative replay on corrected PUBLIC/Hidden-separated v2.

Chosen case is illustrative, aggregate DEV preserved in results/pilot_dev_v2.
It is not an additional independent confirmation or live persona.
"""
import argparse,json
from .pilot_dev_v2 import instances,assess_case

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",choices=("ask_obstacle","ask_clear","refusal","novel_object"),default="ask_obstacle")
    p.add_argument("--json",action="store_true")
    args=p.parse_args()
    target="ask_obstacle" if args.case=="novel_object" else args.case
    novelty="new_objects" if args.case=="novel_object" else "new_combinations"
    pair=next((public,hidden) for public,hidden in instances()
              if hidden.seed==81501 and hidden.world==1 and hidden.novelty==novelty and hidden.scenario==target)
    public,hidden=pair
    row=assess_case(public,hidden,"B6")
    if args.json:
        print(json.dumps(row,ensure_ascii=False,indent=2));return
    print("Pisces C / 校正后的结构化合成演示（选定示例，非独立确认）")
    print("没有当前用户指令；可见既存目标和事件：")
    for event in public.events:
        if event.ref in public.allowed:
            print("  ",event.key,":",event.value if event.value is not None else "未知")
    print("既往独立历史：",len(public.past.episodes),"世界结果；",
          len(public.past.inquiry_feedback),"询问效果记录；",len(public.past.help_feedback),"帮助效果记录")
    for e in row["concern_events"]:
        if e["kind"]=="observe":
            print("形成可追溯内部关切；支持引用",len(e["opportunity"]["refs"]))
        elif e["kind"]=="activate":
            print("原生注意力选中")
    for msg in row["synthetic_messages"]:
        print("模拟询问实际发出：",msg["question"])
        print("模拟回复：",msg["response"] if msg["response"] is not None else "无回复（保留未知）")
    for e in row["action_events"]:
        print(e["operation"],e["kind"],e["reason"])
    print("应询问/实际询问：",row["expected_ask"],row["ask_count"])
    print("应帮助/已独立核验模拟效果：",row["expected_help"],row["help_verified"])
    print("当前模型未连接真实对话、账号或API；草稿仅为合成格式输出。")

if __name__=="__main__":main()
