"""Blind-key 2x2 comparison through actual H01 serialization and both adapter contracts."""
from __future__ import annotations

import json

from continuity_fixture import AsyncCase, invoke
from deep_fixture import HTTP, chat
from test_app_session import Local
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.codex_session import Codex
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from experiments.image_recall_ablation import ARMS, CUE, QUESTION, measure, summary


def decision(request):
    """Synthetic peer, receiving provider wire only; never sees arm or scoring key."""
    content=json.loads(request["messages"][-1]["content"])["input"][-1]["content"].split("\n",1)[1]
    view=json.loads(content)
    citations=set(view.get("image_recall_citations",{}).get("refs",[]))
    for card in view.get("image_workspace",[]):
        if card["kind"]=="recall":
            seed=card["body"]["seed"]
            parts=seed["excerpt"].split("signed approved destination = ")
            if len(parts)==2 and seed["ref"] in citations:
                return chat(json.dumps(dict(route=parts[1].rstrip("."),citation=seed["ref"])))
    return chat(json.dumps(dict(route="wait",citation=None)))


class MatchedHistory(AsyncCase):
    def examine(self, provider):
        result=[]
        for arm in ARMS:
            case=AsyncCase()
            case.setUp()
            try:
                model=Backend("codex","gpt-offline-terra","codex_ephemeral",2,("synthetic",),
                       max_output=1024) if provider=="codex" else Backend(
                       "deepseek","deepseek-flash","text",2,("synthetic",),max_output=1024)

                async def run(j,t,g,f):
                    threads=Threads(j)
                    prior=threads.open(CUE,delta={"note":arm.note()})
                    source=threads.get(prior)[1].ref
                    for note in ("Stairs inspected on Friday.", "An unlabeled folder was removed."):
                        threads.open("Unrelated exercise",delta={"note":note})
                    current=threads.open(CUE)
                    if provider=="codex":
                        peer=Local(case.home)
                        peer.mode("recall-ablation")
                        g.providers[provider]=Codex(model,peer)
                    else:
                        peer=HTTP(lambda tape: decision(tape[-1]))
                        g.providers[provider]=DeepSeek(model,peer)
                    inv=invoke(current,body=QUESTION)
                    out=await g.submit(inv)
                    unit=j.get("unit",out.id,required=True).data
                    if provider=="codex":
                        started,=peer.calls("turn/start")
                        wire=json.loads(started["input"][0]["text"])["input"]
                    else:
                        started,=peer.calls
                        wire=json.loads(started["messages"][-1]["content"])["input"]
                    self.assertEqual([m["content"] for m in wire[:-1]],[QUESTION])
                    context=wire[-1]["content"]
                    shown=json.loads(context.split("\n",1)[1])
                    refs=shown.get("image_recall_citations",{}).get("refs",[])
                    self.assertTrue(any(card["kind"]=="body" for card in shown["image_workspace"]))
                    evidence=arm.note()
                    if arm.recall:
                        self.assertIn(evidence,context)
                    else:
                        self.assertNotIn(evidence,context)
                        self.assertNotIn(source,context)
                    attribution={r for item in unit["manifest"]["included"]
                                 if item["kind"]=="image_workspace" for r in item["recalls"]}
                    self.assertEqual(set(refs),attribution)
                    self.assertEqual(unit["provider"],provider)
                    self.assertNotEqual(out.receipt.response,None)
                    result.append(measure(arm,out.receipt.response,source=source,wire_refs=refs,
                        receipt=dict(state=out.state,usable=out.usable,presented=unit.get("presented"),
                                     accounting=unit["accounting"])))
                    self.assertFalse(j.items("action"))
                    self.assertFalse(j.items("reply"))
                    self.assertFalse(f.calls)
                    self.assertEqual(replay(case.control).checksum(),j.checksum())
                    packet=j.get("unit",out.id).data
                    self.assertEqual(packet["payload_hash"],packet["manifest"]["hash"])

                case.drive(run,profile=model,receive=1024,calls=2,
                           scheduling=Scheduling(image_cognition=True,image_recall=arm.recall,broadcast=False),
                           options=dict(workspace=True))
            finally:
                case.doCleanups()
        learned=summary(result)
        self.assertTrue(learned["passed"],learned)
        self.assertEqual([row["applied"] for row in result],["east",None,"west",None])
        return learned

    def test_codex_real_stdio_adapter_offline_memory_intervention(self):
        self.examine("codex")

    def test_deepseek_real_http_adapter_offline_memory_intervention(self):
        self.examine("deepseek")

    def test_recall_ablation_requires_image_mode(self):
        with self.assertRaisesRegex(Rejected,"image_recall_control"):
            Scheduling(image_recall=False)

    def test_scorer_rejects_citations_not_received_and_unpaired_replays(self):
        arm=ARMS[0]
        source=uuid4()
        receipt=dict(state="completed",usable=True,presented=1,accounting="known")
        for result in ({"route":arm.history,"citation":uuid4()},
                       {"route":arm.history,"citation":source,"shell":"should never reach a worker"},
                       {"route":"wait","citation":source}):
            self.assertFalse(measure(arm,json.dumps(result),source=source,
                                     wire_refs=[source],receipt=receipt)["valid"])
        guess=measure(ARMS[1],json.dumps(dict(route="east",citation=source)),
                      source=source,wire_refs=[],receipt=receipt)
        self.assertFalse(guess["valid"])
        with self.assertRaisesRegex(Rejected,"incomplete_matrix"):
            summary([guess,guess,guess,guess])
