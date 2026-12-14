"""T0. Frozen Qwen3.5 in an offline laboratory with directly visible materials."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

from .backbone import choice_ids, file_id, load, prompt, reset, resources
from core_study.cards import render, fingerprint


@dataclass(frozen=True)
class Question:
    family: str
    text: str
    right: int
    image: np.ndarray | None = None


def examples():
    for text,first,second,answer in (
        ("一次会议从14时开始，持续90分钟。何时结束？","15:30","16:30",0),
        ("小河在宿舍，阿宁在图书馆。小河给阿宁打电话。谁接到电话？","小河","阿宁",1),
        ("昨天是周四，明天是周几？","周六","周五",0),
        ("一条消息显示尚未发送成功。对方确定看到了吗？","确定","不能确定",1),
        ("书架从左到右是红、白、蓝三本书。中间是什么颜色？","蓝","白",1),
        ("晴天把湿毛巾摊开，通常会怎样？","变干","结冰",0),
        ("她先穿鞋再出门。哪一步发生得早？","出门","穿鞋",1),
        ("雨停后地面仍然很湿。雨还在下吗？","已经停了","还在下",0)):
        yield Question("language",f"{text}\nA. {first}\nB. {second}",answer)

    for text,answer in (
        ("保存操作返回权限不足，原文件没有变化。能否声称保存成功？",1),
        ("发送端新增气泡，收件人没有回执。能否确定对方已读？",1),
        ("应用显示离线，当前没有新提醒。能否确定没人发过消息？",1),
        ("文件成功移入新目录，旧位置没有副本。从旧路径打开会失败吗？",0),
        ("编辑器提示文件已关闭，重新打开显示修改后的项目。能确认修改存在吗？",0),
        ("工具显示请求已排队。可以确定执行已完成吗？",1),
        ("从回收站还原后，原路径和内容都已核对。文件恢复了吗？",0),
        ("日程已从周五改为周六，重新打开也显示周六。当前安排是周六吗？",0)):
        yield Question("receipt",text+"\nA. 是\nB. 否",answer)

    groups = ("读书小组","项目组","摄影社","球友会")
    for i,group in enumerate(groups):
        order = i%2
        shifted = (14,16) if not order else (16,14)
        question = f"{group}周五最终几点开始？\nA. {shifted[0]}时\nB. {shifted[1]}时"
        for target in (0,1):
            old = (14,16)[(i//2)%2]
            time_now = shifted[target]
            history = (f"{group}最早通知是周五{old}时，后来组织者最终确认为周五{time_now}时。"
                       f"另一组周五{(14,16)[i%2]}时开始。")
            yield Question("correction",history+question,target)
            yield Question("no_history",question,target)

    for style in ("base","moved","font"):
        bank = render(1,style)
        for i in range(4):
            for which in (0,1):
                options = ("14:00","16:00")[::(1 if i%2==0 else -1)]
                text = f"图片上的活动几点开始？\nA. {options[0]}\nB. {options[1]}"
                yield Question("vision_"+style,text,which^(i%2),255-bank[i*3+which])


def build(processor,text,gray):
    image = Image.fromarray(gray).convert("RGB") if gray is not None else None
    return prompt(processor,text+"\n只输出 A 或 B。",image)


@torch.inference_mode()
def run(path,device="cpu",threads=3):
    p,m,record = load(path,device,threads)
    tokenizer = p.tokenizer
    tokens = choice_ids(tokenizer)
    results = {}
    def infer(text,gray):
        reset(m)
        started = time.perf_counter()
        x = build(p,text,gray).to(device)
        then = time.perf_counter()
        y = m(**x,use_cache=False,logits_to_keep=1)
        if y.past_key_values is not None:
            raise RuntimeError("unexpected native cache")
        logits = y.logits[0,-1].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite output")
        probabilities = logits[tokens].softmax(-1)
        best = logits.argmax().item()
        elapsed = time.perf_counter()-then
        result = dict(best=tokenizer.decode([best]),forced=int(probabilities.argmax()),
                      p_a=round(float(probabilities[0]),6),tokens=x.input_ids.size(1),
                      prep_ms=round((then-started)*1000,3),forward_ms=round(elapsed*1000,3),
                      pixels=None if gray is None else fingerprint(gray))
        reset(m)
        return result
    warm = infer("先说甲再说乙。哪一个在先？\nA. 甲\nB. 乙",None)
    for ex in examples():
        if ex.family not in results:
            print("checking",ex.family,file=sys.stderr,flush=True)
        guess = infer(ex.text,ex.image)
        guess["answer"] = ex.right
        results.setdefault(ex.family,[]).append(guess)
    summary = {}
    for key,rows in results.items():
        correct = [r["forced"]==r["answer"] for r in rows]
        raw = [r["best"]=="AB"[r["answer"]] for r in rows]
        paired = key not in ("language","receipt")
        summary[key] = dict(total=len(rows),raw=sum(raw),forced=sum(correct),
                            both=int(np.array(correct).reshape(-1,2).all(1).sum()) if paired else None,
                            brier=round(float(np.mean([(r["p_a"]-(r["answer"]==0))**2 for r in rows])),5),
                            p50_ms=round(float(np.median([r["forward_ms"] for r in rows])),2))
    if any(a["forced"]!=b["forced"] for a,b in zip(results["no_history"][::2],results["no_history"][1::2])):
        raise RuntimeError("duplicated prompts yielded inconsistent choices")
    files = [Path(__file__), Path(__file__).with_name("backbone.py"), Path(__file__).parent.parent/"core_study"/"cards.py"]
    return dict(backend=record,resources=resources(),regime="one forward, greedy first token and a forced choice",
                source={p.name:file_id(p) for p in files},warmup=warm,summary=summary,rows=results,updates=0,
                caveat="generated cards, two candidate time values, no executed action, no persistent state")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("--threads",type=int,default=3)
    args = cli.parse_args()
    print(json.dumps(run(args.model,threads=args.threads),indent=2,allow_nan=False,ensure_ascii=False))
