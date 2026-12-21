"""Synthetic regression: scoped monolith stop after scheduler launch but before native Host.step admission."""
import asyncio
from types import SimpleNamespace
from continuity_fixture import AsyncCase
from test_role_stop_admission import MailHarness
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.native import Host, ScopedNativeEntryDeclined
from pisces_h01.continuity.journal import replay

class NativeEntryScope(AsyncCase):
    def exercise(self,mode):
        async def run(j,t,g,p):
            seen=[]
            async def step(tid):
                seen.append(tid)
                # Legal revocation, after owner launched task but before the
                # actual native entry guard. No provider or child launched.
                if mode=='force':
                    await g.control('force')
                else:
                    await g.control('stop','monolith')
                if mode=='generic':
                    # A model/service rejection must not masquerade as typed
                    # native-entry proof, even when monolith is disabled.
                    raise Rejected('not_permitted')
                if mode=='guard':
                    g.controls.guard=lambda:False
                try:
                    return await Host.step(h,tid)
                except ScopedNativeEntryDeclined:
                    if mode=='late_force':
                        await g.control('force')
                    raise
            async def stop(): pass
            h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
               wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={},stop=stop))
            dm=MailHarness(h,t)
            async def wait(seconds):
                if g.controls.status('monolith')=='role_stopped' and not g.controls.status():
                    dm.go.set()
                await asyncio.sleep(.005)
            owner=Cognition(h,direct=dm,wait=wait)
            report=await asyncio.wait_for(owner.run(),10)
            facts=[j.detail(k)['facts'] for k in j.order if j.events[k]['kind']=='runtime.control']
            print(mode,'report',report['phase'],report['failures'],'started/ended',report['started'],report['ended'],'responder outcomes',len(dm.outcomes),'control',facts,flush=True)
            self.assertEqual(len(seen),1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(g.ledger.pending())
            if mode=='scoped':
                self.assertEqual(report['phase'],'stop',report)
                self.assertEqual((report['started'],report['ended']),(0,0))
                self.assertEqual(report['failures'],[])
                self.assertEqual(len(dm.outcomes),1)
                self.assertTrue(dm.outcomes[0].usable)
                self.assertEqual([x[0].envelope['role'] for x in p.calls],['responder'])
                runtime=j.get("runtime",g.grant.id).data
                self.assertEqual((runtime['state'],runtime['phase'],runtime['started']),('released','role_stopped',0))
            else:
                self.assertEqual(report['phase'],'force' if mode in ('force','late_force') else
                                 'operator_stop' if mode=='guard' else 'not_admitted',report)
                self.assertFalse(dm.outcomes)
                self.assertFalse(p.calls)
                if mode=='generic':self.assertEqual(report['failures'],['not_permitted'])
        self.drive(run,paired_dm=True,options=dict(workspace=True),duration=120000,rounds=1)

    def test_independent_responder_survives_native_entry_role_stop(self):self.exercise('scoped')
    def test_scope_does_not_hide_generic_rejection(self):self.exercise('generic')
    def test_native_entry_global_force_remains_stop(self):self.exercise('force')
    def test_native_entry_role_stop_does_not_hide_owner_loss(self):self.exercise('guard')
    def test_force_after_typed_preflight_before_finish_remains_global(self):self.exercise('late_force')
