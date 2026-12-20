"""Two actual shellm runs, a shared provider slot, and an operator drain during the wait."""
import asyncio
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
from pisces_h01 import budget
from pisces_h01.codec import canonical
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash,until


class Queue(AsyncCase):
    def test_M07_C15_stop_with_one_presented_one_still_waiting(self):
        async def scenario(j,t,g,p):
            b=Threads(j).open("Separate subject")
            started=asyncio.Event()
            finish=asyncio.Event()
            async def provider(packet,ticket,q):
                self.assertEqual(packet.envelope["thread"],t)
                started.set()
                await asyncio.wait_for(finish.wait(),32)
                return bash("printf 'settled' > receipt\nFINAL='Pause.'")
            p.respond=provider
            async with Host(g,self.native) as h:
                active=asyncio.create_task(h.step(t))
                await asyncio.wait_for(started.wait(),25)
                waiting=asyncio.create_task(h.step(b))
                try:
                    await until(lambda:len(g.queue)==1,22)
                    await g.drain()
                    stop,=[j.detail(k)["facts"] for k in j.order if j.events[k]["kind"]=="runtime.drain"]
                    self.assertEqual(stop["queued"],1)
                    self.assertEqual(stop["active"],p.calls[0][0].envelope["request"])
                finally:
                    finish.set()
                done,idle=await asyncio.gather(active,waiting)
                self.assertEqual((self.native.work/"receipt").read_text(),"settled")
                self.assertEqual((len(g.ledger.current()),len(p.calls),len(done.jobs)),(1,1,1))
                self.assertEqual(budget.snapshot(self.control.directory)["calls_used"],1)
                self.assertFalse(idle.units or idle.jobs or g.ledger.pending())
                events=[row for row in j.items("action").values() if row.data["thread"]==b]
                self.assertFalse(events)
                outcome=dict(queued=1,active=1,submitted=1,settled=1,queued_charged=0,
                             queued_jobs=len(idle.jobs),finish=idle.finish,code=idle.code,errors=idle.errors)
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"queued-drain.json").write_text(canonical(outcome))
                self.assertEqual((idle.finish,idle.code,idle.errors),("drain",0,[]))
                self.assertEqual((done.finish,done.code,done.errors),("local_final",0,[]))
        self.drive(scenario,calls=6)
