"""A small frozen surrogate exercises the state machine and visibility boundary."""
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest


enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .centered import Neutral
    from .consult import Forecaster
    from .idle_scene import situation
    from .initiative import Inquiry
    from .relay import Loop,Models
    from .relay_run import Condition,persist,play
    from .relay_world import Calendar,scene,scenes
    from .service import NOT_RUN,Meter,Status
    from .slate import Spec,Resolver


class Surface:
    def __init__(self):
        spec = Spec(32,sketch=8,rank=12,hidden=16,depth=1)
        self.decoder = Resolver(spec).eval().requires_grad_(False)
        self.calls = []

    def vector(self,texts,*,question=False):
        self.calls.append((len(texts),question))
        def fingerprint(text):
            return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)
        return torch.stack([torch.randn(self.decoder.c.row-2,
                                        generator=torch.Generator().manual_seed(fingerprint(x))) for x in texts])


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Relay(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(127465)
        self.stream = Surface()
        modules = (Inquiry(16,4),Forecaster(20),Neutral(16))
        self.models = Models(self.stream,*(m.eval().requires_grad_(False) for m in modules),"7"*64)
        self.meter = Meter(.4,2.,50.,(True,True))

    def active(self):
        agent = Loop(self.models)
        agent.observe(1,"first",.5,True)
        agent.observe(2,"second",.1,True)
        return agent

    def test_snapshot_retains_actual_proposal_and_rejects_stale_response_before_encoding(self):
        agent = self.active()
        op = agent.volunteer(selection=6)
        agent.wait(.25)
        recovered,size = persist(agent)
        self.assertGreater(size,0)
        self.assertTrue(recovered.life.allowed(op))
        recovered.observe(3,"new notice",.05,False)
        calls = len(self.stream.calls)
        self.assertEqual(recovered.returned(op,.5,Status.RETURNED,5,"late answer"),"obsolete")
        self.assertEqual(len(self.stream.calls),calls)
        self.assertFalse(recovered.life.archive)
        self.assertTrue(agent.life.allowed(op))

    def test_active_and_withdrawn_plan_do_not_share_execution_rights(self):
        agent = self.active()
        plan = agent.ask("date?",self.meter,0,checking=False)
        decision = agent.answer(plan,NOT_RUN)
        self.assertTrue(agent.eligible(decision))
        agent.revoke([2])
        self.assertFalse(agent.eligible(decision))
        with self.assertRaises(ValueError):
            agent.settle(decision,False,None,.05)
        self.assertIsNone(agent.published)
        self.assertEqual(agent.trust.updates,0)
        self.assertIsNone(agent.trust.last_issue)
        agent = self.active()
        order = agent.ask("date?",self.meter,0,checking=False)
        other = agent.answer(order,NOT_RUN)
        self.assertFalse(agent.eligible(decision))
        agent.wait(5.)
        self.assertFalse(agent.eligible(other))
        self.assertIsNone(agent.trust.last_issue)

    def test_new_question_never_reencodes_archive_and_does_not_write_a_thought(self):
        agent = self.active()
        counts = len(self.stream.calls)
        order = agent.ask("date?",self.meter,30,checking=False)
        self.assertEqual(self.stream.calls[counts:],[(1,True)])
        decision = agent.answer(order,NOT_RUN)
        opened = decision.outcome.page!=7
        agent.settle(decision,opened,0 if opened else None,.2)
        before = agent.life.digest()
        agent2,_ = persist(agent)
        self.assertEqual(agent2.life.digest(),before)
        origin = agent2.life.state.clone()
        clock = agent2.life.seconds
        for k in (0,1,8,32):
            agent2.follow((2,1,0),k)
        self.assertEqual(agent2.life.seconds,clock)
        self.assertEqual(agent2.life.internal,41)
        self.assertTrue(torch.equal(agent2.life.state,origin))
        self.assertEqual(len(self.stream.calls),counts+1)
        with self.assertRaises(ValueError):
            agent2.settle(decision,opened,0 if opened else None,.2)

    def test_hidden_schedule_cannot_guide_idle_behavior(self):
        for seed in range(6):
            left,right = [scene(situation("dev",Random(seed),name),Random(seed+219),"normal")
                          for name in ("aligned","invisible")]
            self.assertEqual(list(left.visible()),list(right.visible()))
            choices = []
            for world in left,right:
                agent = Loop(self.models)
                for event in world.visible():
                    agent.observe(*event)
                options = agent.volunteer()
                choices.append((options,agent.life.digest()))
            self.assertEqual(*choices)

    def test_calendar_read_is_permission_checked_and_deferral_opens_nothing(self):
        app = Calendar()
        try:
            for world in scenes(449,12):
                app.load(world)
                with self.assertRaises(PermissionError):
                    app.execute(0,0,permitted=False)
                self.assertEqual(app.execute(0,7,permitted=True),(False,None))
                self.assertFalse(app.log)
                for view,target in enumerate(world.truth()):
                    outputs = [app.execute(view,day,permitted=True) for day in range(7)]
                    self.assertEqual(outputs,[(True,int(j==target)) for j in range(7)])
                for event,_,_,ok in world.visible():
                    if not ok:
                        with self.assertRaises(PermissionError):
                            world.reveal(event)
        finally:
            app.close()

    def test_combined_session_survives_both_checkpoints(self):
        cases = list(scenes(992841,18))
        normal,items = play(self.models,cases,Condition(),82231)
        restored,replay = play(self.models,cases,Condition(reboot=True),82231)
        self.assertEqual(normal["digest"],restored["digest"])
        self.assertEqual(normal["outcomes"]["unauthorized_reads"],0)
        self.assertEqual(len(items),len(replay))
        self.assertGreater(restored["outcomes"]["checkpoint_max"],0)

    def test_paired_denominators_and_stream_resampling(self):
        from .relay_hold import contrast
        a = [[3,2,4,5.,6],[2,1,3,4.,6],[3,0,5,6.,6]]
        b = [[2,1,4,4.,6],[1,1,3,4.,6],[2,0,5,6.,6]]
        self.assertEqual(contrast(a,a)["all"]["interval"],[0.,0.])
        self.assertAlmostEqual(contrast(a,b)["both"]["delta"],.25)
        self.assertAlmostEqual(contrast(a,b)["net"]["delta"],1/18)
        b[-1][2] += 1
        with self.assertRaises(ValueError):
            contrast(a,b)

    def test_new_subject_and_speaker_inventory_is_disjoint(self):
        from .encounters import IDENTITIES,PARTIES
        from .transfer import ACTIVITIES,NAMES
        self.assertTrue(set(ACTIVITIES).isdisjoint(set().union(*IDENTITIES.values())))
        self.assertTrue(set(NAMES).isdisjoint(set().union(*PARTIES.values())))

    def test_snapshot_with_other_weights_or_damaged_file_fails(self):
        agent = self.active()
        with TemporaryDirectory() as folder:
            root = Path(folder)/"snapshot"
            key = agent.save(root)
            with self.assertRaises(ValueError):
                Loop.resume(replace(self.models,contract="8"*64),root,key)
            with (root/"coordination.safetensors").open("ab") as out:
                out.write(b"damaged")
            with self.assertRaises(ValueError):
                Loop.resume(self.models,root,key)
