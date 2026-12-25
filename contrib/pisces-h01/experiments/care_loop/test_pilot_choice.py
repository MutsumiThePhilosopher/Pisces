import unittest
from . import test_pilot
from .action_choice import ActionFeedback
from .pilot import Affordance
from .pilot_choice import choose_pulse

class ChoiceIntegration(unittest.TestCase):
    def setup_case(self):
        base=test_pilot.Pilot();base.setUp()
        ctx=base.view.case.facts
        offers=(Affordance("g0","check_info",(("key","irrelevant"),),"read",.5),*base.aff)
        # Support is prior observed authorized outcome, not a fixture goal.
        fb=tuple(ActionFeedback(f"af-{op}-{i}","synthetic","g0",ctx,op,
                                 op=="prepare_draft",1,verified=True)
                 for op in ("check_info","prepare_draft") for i in range(3))
        from dataclasses import replace
        auth=replace(base.auth,operations=frozenset({"prepare_draft","check_info"}),
                     refs=base.auth.refs|{f.ref for f in fb})
        base.env.info["irrelevant"]="not useful"
        return base,ctx,offers,fb,auth
    def test_learned_choice_actually_reaches_effect(self):
        b,ctx,offers,fb,auth=self.setup_case()
        choice,board,result=choose_pulse(b.o,offers,fb,ctx,b.events,b.actions,auth,b.env,now=5)
        self.assertEqual(choice.index,1)
        self.assertEqual(result.state,"succeeded")
        self.assertEqual(b.env.effects[0].operation,"prepare_draft")
        self.assertEqual(len(b.env.effects),1)
        self.assertTrue({f.ref for f in fb if f.operation=="prepare_draft"}<=set(b.actions[0].refs))
    def test_cheapest_actual_independent_verifier_fails(self):
        b,ctx,offers,fb,auth=self.setup_case()
        choice,board,result=choose_pulse(b.o,offers,fb,ctx,b.events,b.actions,auth,b.env,now=5,mode="cheapest")
        self.assertEqual(choice.index,0)
        self.assertEqual(result.state,"failed")
        self.assertEqual(b.env.effects[0].operation,"check_info")
    def test_unadmitted_history_no_action(self):
        from dataclasses import replace
        b,ctx,offers,fb,auth=self.setup_case()
        auth=replace(auth,refs=b.auth.refs)
        choice,board,result=choose_pulse(b.o,offers,fb,ctx,b.events,b.actions,auth,b.env,now=5)
        self.assertIsNone(choice.index);self.assertIsNone(result)
        self.assertFalse(b.env.effects)
