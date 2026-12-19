"""Deliver a genuine simulated Slack input between a reservation and its ACK."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from sandbox import managed_period as owner, period_channel as channel, sealed
from test_dual_vault import old_checkout, run
from test_period_mail import private_log


class CrossedAck(unittest.TestCase):
    def test_C01_C05_M05_M11_no_dispatch_after_changed_readset(self):
        self.exercise("codex")

    def test_M09_M11_crossed_native_tool_continuation(self):
        self.exercise("deepseek")

    def exercise(self,backend):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d).resolve()
            slot=folder/"slot"
            legacy=old_checkout(folder)/"deploy/pisces-night"
            p=subprocess.run([legacy,"--offline",slot,"--once"],input=b"Two chapters",capture_output=True,
                             timeout=140,env=sealed.BASE_ENV)
            self.assertEqual(p.returncode,0,p.stderr[-300:])
            original=private_log(slot,1)
            original_store=owner.offline_store
            send=channel.Port.send
            reserve=channel.Authority.reserve
            targets=[]
            async def observe(authority,row):
                e=row["envelope"]
                if e["provider"]==backend and e["role"]=="monolith":
                    targets.append(e["request"])
                await reserve(authority,row)
            held=[]
            delivered=[]
            ack=[]
            def simulated(p,stack):
                store=original_store(p,stack)
                base=store.rpc
                def rpc(token,method,data):
                    packet,scopes=base(token,method,data)
                    if method=="conversations.history" and (held or delivered):
                        first,=packet["messages"]
                        second=dict(first,text="Consider the earlier chapter as well.",
                                    ts=f"{p.started+1}.123456")
                        packet=dict(packet,messages=[second,first])
                    return packet,scopes
                store.rpc=rpc
                return store
            async def reorder(port,op,**data):
                index=int(backend=="deepseek")
                if op=="reserved" and len(targets)>index and data["request"]==targets[index]:
                    held.append(data)
                    return
                await send(port,op,**data)
                if op=="mail.input" and held:
                    delivered.append(True)
                if op=="mail.result" and held and delivered:
                    ack.append(held.pop())
                    await send(port,"reserved",**ack[-1])
            with patch.object(owner,"offline_store",simulated),patch.object(channel.Port,"send",reorder), \
                 patch.object(channel.Authority,"reserve",observe):
                owner.entry("offline-dual",str(slot))
            self.assertEqual(len(ack),1)
            path,=slot.glob("v2-*")
            ordinal=ack[0]["ordinal"]
            receipt=json.loads((path/f"receipt-{ordinal:03}").read_bytes())
            self.assertEqual(receipt["provider"],backend)
            following=json.loads((path/f"reservation-{ordinal+1:03}").read_bytes())
            self.assertEqual(following["role"],"responder")
            self.assertEqual(receipt["request"],ack[0]["request"])
            self.assertEqual(receipt["reason"],"changed_before_send")
            self.assertFalse(receipt["calls"])
            self.assertIsNone(receipt["usage"])
            stats=run([BASE/"deploy/pisces-continuity","--status",slot],None,sealed.BASE_ENV)
            self.assertEqual(stats["withdrawn"],1)
            self.assertFalse(stats["active"] or stats["unresolved"])
            self.assertTrue(stats["archived"])
            from test_period_vault import changes
            jobs=changes(slot,2,"reply")
            self.assertEqual(sum(c["data"]["state"]=="simulated" for c in jobs),2)
            self.assertEqual(stats["messages"]["reply"],2)
            self.assertTrue(stats["messages"]["simulated"])
            self.assertEqual(stats["messages"]["delivered"],0)
            self.assertEqual(private_log(slot,1),original)
            self.assertTrue(private_log(slot,2).startswith(original))
