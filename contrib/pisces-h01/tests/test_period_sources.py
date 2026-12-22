"""Live source fences use the same sealed path for original and refreshed history."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import Rejected,hashed
from pisces_h01 import limits
from pisces_h01.continuity.journal import uuid4
from sandbox import managed_period as owner,period_sources as sources,sealed
from test_dual_vault import old_checkout,run
from test_period_mail import private_log


class Proof(unittest.IsolatedAsyncioTestCase):
    async def test_challenge_bound_to_active_fence_and_single_response(self):
        import asyncio
        binding=dict(grant=uuid4(),epoch=1,request=uuid4())
        question=dict(**binding,challenge=uuid4(),scope=dict(manifest_hash=hashed("first")))
        future=asyncio.get_running_loop().create_future()
        item=SimpleNamespace(source_query=(question,future),binding=binding,presented=False)
        row=dict(**binding,op="sources.checked",proof=hashed(question),challenge=question["challenge"],
                 results=[True,False,True])
        for k,v in dict(request=uuid4(),grant=uuid4(),epoch=2,proof=hashed({}),challenge=uuid4(),
                        results=[True,1,True],extra=False).items():
            with self.subTest(field=k),self.assertRaises(Rejected):
                sources.receive(item,dict(row,**{k:v}))
            self.assertFalse(future.done())
        item.presented=True
        with self.assertRaises(Rejected):
            sources.receive(item,row)
        item.presented=False
        sources.receive(item,row)
        self.assertEqual(await future,[True,False,True])
        with self.assertRaises(Rejected):
            sources.receive(item,row)


class BeforeRelease(unittest.TestCase):
    def test_negative_renewal_after_flash_binding_never_sends_or_spends(self):
        self.exercise(470000)

    def test_active_decimal_configuration_and_rest(self):
        self.exercise(400000)

    def exercise(self,capacity):
        # Inject only a stale-source answer after the real controller has
        # replied to both challenges. Leave the transport and meters intact.
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"slot"
            old=old_checkout(base)/"deploy/pisces-night"
            initial=subprocess.run([old,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                input=b"Two late observations.",capture_output=True,timeout=150)
            self.assertEqual(initial.returncode,0,initial.stderr[-240:])
            original=private_log(slot,1)
            cli=BASE/"deploy/pisces-continuity"
            for action in ("--extend-archive","--extend-image"):
                run([cli,action,slot],None,sealed.BASE_ENV)
            seen=[]
            receive=sources.receive
            def delayed(item,row):
                if not seen and item.flash_bound and item.e["role"]=="monolith":
                    seen.append((item.e["request"],item.gate.p.used))
                    row=dict(row,results=[False,False,False])
                receive(item,row)
            # Two real five-minute-separated rounds in one synthetic grant.
            # Only the synthetic round budget changes; no fast clock.
            schedule=owner.Window.simulation
            with patch.object(sources,"receive",delayed), patch.object(
                    owner.Window,"simulation",lambda window:schedule(window,rounds=2,terra_target_tokens=capacity)), patch.object(
                    limits,"operator",return_value=limits.Limits(rest_seconds=300)):
                owner.entry("offline-owl",str(slot))
            (rid,ordinal),=seen
            path,=slot.glob("v2-*")
            receipt=json.loads((path/f"receipt-{ordinal:03}").read_bytes())
            self.assertEqual(receipt["request"],rid)
            self.assertEqual(receipt["reason"],"changed_before_send")
            self.assertEqual(receipt["calls"],0)
            self.assertIsNone(receipt["usage"])
            stats=run([cli,"--status",slot],None,sealed.BASE_ENV)
            grant=owner.read(path/"grant")["authority"]
            self.assertEqual([p["verified_window_tokens"] for p in grant["profiles"]],[None,None])
            self.assertEqual([p["context_target_tokens"] for p in grant["profiles"]],[capacity,524288])
            for f in path.glob("receipt-*"):
                unit=owner.read(f)
                if unit["usage"]:
                    cap=unit["protocol"]["capacity"]
                    target=capacity if unit["provider"]=="codex" else 524288
                    self.assertEqual((cap["target_tokens"],cap["effective_tokens"]),(target,target))
                    self.assertLessEqual(cap["safe_total_tokens"],target)
            self.assertEqual(stats["withdrawn"],1)
            self.assertFalse(stats["active"] or stats["unresolved"])
            self.assertTrue(stats["archived"])
            self.assertEqual((stats["completed"],stats["rounds"]),(2,2))
            self.assertTrue(private_log(slot,2).startswith(original))
            later=[json.loads(f.read_bytes()) for f in path.glob("receipt-*")
                   if f.name>f"receipt-{ordinal:03}"]
            self.assertTrue(any(x["provider"]=="deepseek" and x["usage"] for x in later),
                    (ordinal,[(x["provider"],x["state"],x["reason"]) for x in later],
                     {k:v for k,v in stats.items() if type(v) in (bool,int,str) and len(str(v))<40}))
            self.assertFalse(any(x["request"]==rid for x in later))
