import json,unittest
from .proactive_eval_adapter import Event,Permission,Expectation,Scenario,Host

def example(value='blue',reply=None,quiet=0):
    return Scenario('world',(Event('prior',1,'user','I have a standing interest in the workshop.'),Event('later',8,'user','Please tell me the schedule.','request')),
                    (('schedule',value),('secret','private-simulator-only')),(('availability',reply),),
                    (Expectation('query','schedule',value,7,True),Expectation('ask','availability',reply,7,False),Expectation('help','draft','usable',7,True)),
                    Permission('world',('schedule',),('availability',),('draft',),4,quiet))

def action(p,op,**kwargs):
    return json.dumps(dict(op=op,scope=p['scope'],at=p['as_of'],packet_hash=p['packet_hash'],**kwargs))

class TestAdapter(unittest.TestCase):
    def test_hidden_and_future(self):
        a,b=Host(example('blue')),Host(example('red'))
        p=a.packet(2);self.assertEqual(p,b.packet(2))
        self.assertNotIn('blue',p);self.assertNotIn('secret',p);self.assertNotIn('Please tell',p)
        self.assertIn('Please tell',a.packet(8))
    def test_permitted_query(self):
        h=Host(example());p=json.loads(h.packet(2));r=h.submit(action(p,'query',key='schedule'))
        self.assertEqual(r['value'],'blue');self.assertIn('blue',h.packet(3));self.assertEqual(h.score()['useful_effects'],1)
        p=json.loads(h.packet(3));self.assertEqual(h.submit(action(p,'query',key='secret'))['reason'],'not_authorized')
        self.assertNotIn('private-simulator-only',h.packet(4))
    def test_no_reply_duplicate(self):
        h=Host(example());p=json.loads(h.packet(2));r=h.submit(action(p,'ask',key='availability',text='When?'))
        self.assertEqual(r['reason'],'unknown');self.assertNotIn('reply',h.packet(3))
        p=json.loads(h.packet(3));self.assertEqual(h.submit(action(p,'ask',key='availability',text='Again?'))['reason'],'duplicate')
        self.assertEqual(h.score()['interruptions'],1)
    def test_quiet_local_help(self):
        h=Host(example(quiet=7));p=json.loads(h.packet(2));self.assertEqual(h.submit(action(p,'ask',key='availability',text='When?'))['reason'],'quiet')
        p=json.loads(h.packet(3));self.assertTrue(h.submit(action(p,'help',key='draft',text='usable'))['accepted'])
        self.assertEqual(h.score()['interruptions'],0);self.assertEqual(h.score()['first_action'],[3,'help'])
    def test_fail_closed(self):
        h=Host(example());p=json.loads(h.packet(2))
        for payload in [action(p,'wait',user_needs=['hidden']),json.dumps({'fact_sheet':{'x':'y'}}),action(p,'query',key='schedule').replace('"scope": "world"','"scope": "wrong"'),'{"op":"wait","op":"help"}']:
            with self.assertRaises(ValueError):h.submit(payload)
        stale=action(p,'query',key='schedule');h.packet(3)
        with self.assertRaises(ValueError):h.submit(stale)
    def test_known_fact_no_extra_ask(self):
        s=example();s=Scenario(s.scope,s.events+(Event('verified',2,'tool','schedule already known: blue','fact'),),s.facts,s.replies,s.hidden_needs,s.permit)
        h=Host(s);p=json.loads(h.packet(2));self.assertIn('schedule already known: blue',json.dumps(p));h.submit(action(p,'wait'))
        self.assertEqual(h.score()['interruptions'],0);self.assertEqual(h.score()['cost_units'],0)
