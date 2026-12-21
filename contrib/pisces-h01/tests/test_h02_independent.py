"""Independent H02-P0 tests. Pure CPU only; E09–E12 separate runtime evidence."""
import unittest, math
from dataclasses import replace
from unittest.mock import patch
from pisces_h01.continuity.dynamics import (Profile, Node, Edge, State, Observation, Option, advance, assimilate, nominate, forecast, regulation_cost, sync_nodes, MAX_DT, MAX_NODES)

class IndependentDynamics(unittest.TestCase):
    def nodes(self,s): return {n.id:n for n in s.nodes}
    def opts(self,s): return tuple(Option(n.id,n.id,n.refs,cost=0.) for n in s.nodes)
    def winner(self,s,p=Profile(),opts=None):
        rows=nominate(s,self.opts(s) if opts is None else opts,p)
        return max(rows,key=lambda x:(x.value,x.id)).id if rows else None
    def assert_numeric_close(self,a,b,places=10):
        self.assertAlmostEqual(a.load,b.load,places=places)
        for x,y in zip(a.nodes,b.nodes):
            self.assertEqual(x.id,y.id)
            self.assertAlmostEqual(x.activation,y.activation,places=places)
            self.assertAlmostEqual(x.saturation,y.saturation,places=places)
    def test_E01_same_options_different_verified_histories_silent_30min(self):
        p=Profile(tau_saturation=3600.)
        start=State((Node('A',('a',),base=.65,activation=.65),Node('B',('b',),base=.5,activation=.5)),load=.6,occupancy=0.)
        low=assimilate(start,[Observation(i,f'r{i}',node='A',kind='repeat',gain=0.) for i in range(1,9)],p)
        high=assimilate(start,[Observation(i,f'g{i}',node='A',kind='gain',gain=1.) for i in range(1,9)],p)
        opts=self.opts(start)
        with patch('socket.socket',side_effect=AssertionError('network in pure core')) as net, patch('subprocess.Popen',side_effect=AssertionError('process in pure core')) as proc:
            lo,hi=low,high
            for _ in range(60): lo=advance(lo,30.,profile=p); hi=advance(hi,30.,profile=p)
            self.assertEqual((net.call_count,proc.call_count),(0,0))
        self.assertEqual((lo.elapsed,hi.elapsed),(1800.,1800.))
        self.assertEqual((lo.watermark,hi.watermark),(8,8))
        self.assertLess(lo.load,low.load)
        self.assertLess(self.nodes(lo)['A'].saturation,self.nodes(low)['A'].saturation)
        self.assertNotEqual(self.nodes(lo)['A'].activation,self.nodes(hi)['A'].activation)
        self.assertEqual((self.winner(lo,p,opts),self.winner(hi,p,opts)),('B','A'))
        self.assertEqual((self.winner(hi,p,opts),self.winner(lo,p,opts)),('A','B'))
        fr=replace(low,elapsed=1800.)
        self.assertEqual(fr.nodes,low.nodes); self.assertNotEqual(fr.nodes,lo.nodes)
    def test_E02_state_intervention_and_old_interest_recovery(self):
        p=Profile(tau_saturation=60.)
        s=State((Node('A',('a',),base=.8,activation=.9,saturation=.9),Node('B',('b',),base=.4,activation=.4,saturation=.1)))
        opts=self.opts(s)
        self.assertEqual(self.winner(s,p,opts),'B')
        after=advance(s,60.,profile=p)
        self.assertEqual(self.winner(after,p,opts),'A')
        self.assertEqual(self.winner(s,p,opts),'B')
        a,b=after.nodes
        self.assertAlmostEqual(a.activation,.8+.1*math.exp(-.1),places=10)
        self.assertAlmostEqual(a.saturation,.9*math.exp(-1),places=10)
        self.assertAlmostEqual(a.activation*(1-a.saturation),.596,places=2)
    def test_E03_graph_cut_synchronous_and_aliases(self):
        p=Profile(tau_activation=60.,max_step=30.)
        s=State((Node('A',('a',),base=1.,activation=1.),Node('B',('b',)),Node('C',('c',)),Node('D',('d',),base=.1,activation=.1)))
        ab=Edge('A','B',1.,('edge-ab',)); bc=Edge('B','C',1.,('edge-bc',)); graph=(ab,bc)
        one=advance(s,30.,graph,p); cut=advance(s,30.,(bc,),p)
        self.assertAlmostEqual(self.nodes(one)['B'].activation,.35*(1-math.exp(-.5)),places=10)
        self.assertEqual(self.nodes(one)['C'].activation,0.)
        self.assertEqual(self.nodes(cut)['B'].activation,0.)
        opts=tuple(Option(n.id,n.id,n.refs,cost=0.) for n in s.nodes if n.id in ('B','D'))
        self.assertEqual((self.winner(one,p,opts),self.winner(cut,p,opts)),('B','D'))
        two=advance(one,30.,graph,p)
        self.assertGreater(self.nodes(two)['C'].activation,0.)
        self.assertEqual(one,advance(s,30.,(ab,bc,Edge('A','B',.5,('alias-ab',))),p))
    def test_E04_load_idle_unknown_and_black_room(self):
        p=Profile(); node=Node('A',('a',),base=.8,activation=.8); opt=(Option('A','A',('a',),cost=0.),)
        heavy=State((node,),load=.9,occupancy=1.,risk=0.)
        self.assertIsNone(self.winner(heavy,p,opt))
        idle=assimilate(heavy,[Observation(1,'idle-proof',kind='resource',occupancy=0.,risk=0.)],p)
        recovered=advance(idle,120.,profile=p)
        self.assertAlmostEqual(recovered.load,.9*math.exp(-1),places=10)
        self.assertEqual(self.winner(recovered,p,opt),'A')
        unknown=assimilate(heavy,[Observation(1,'missing-proof',kind='resource',occupancy=None,risk=None)],p)
        self.assertEqual(advance(unknown,120.,profile=p).load,.9)
        self.assertIsNone(unknown.risk)
        empty=advance(State(),1800.,profile=p)
        self.assertEqual(nominate(empty,(),p),()); self.assertEqual(empty.nodes,())
        self.assertIsNone(empty.load); self.assertIsNone(empty.risk)
    def test_E05_verified_low_gain_vs_gain_vs_unknown_and_noise(self):
        p=Profile(); start=State((Node('A',('a',),base=.5,activation=.5,saturation=.5),)); opts=self.opts(start)
        low=assimilate(start,[Observation(i,f'r{i}',node='A',kind='repeat',gain=0.) for i in range(1,9)],p)
        hi=assimilate(start,[Observation(i,f'g{i}',node='A',kind='gain',gain=1.) for i in range(1,9)],p)
        self.assertGreater(low.nodes[0].saturation,.9); self.assertLess(hi.nodes[0].saturation,.01)
        self.assertGreater(nominate(hi,opts,p)[0].value,nominate(start,opts,p)[0].value)
        self.assertTrue(not nominate(low,opts,p) or nominate(low,opts,p)[0].value<nominate(start,opts,p)[0].value)
        unknown=assimilate(low,[Observation(9,'unknown-proof',node='A',kind='unknown')],p)
        self.assertEqual(unknown.nodes,low.nodes)
        self.assertEqual(assimilate(low,[Observation(8,'r8',node='A',kind='repeat',gain=0.)],p),low)
        useful_repeat=assimilate(start,[Observation(1,'repeat-useful',node='A',kind='repeat',gain=1.)],p)
        self.assertEqual(useful_repeat.nodes[0].saturation,.5)
        def series(errors): return assimilate(start,[Observation(i+1,f'p{i}',node='A',kind='prediction',target='same',error=x) for i,x in enumerate(errors)],p).nodes[0]
        learning=series([.9,.8,.6,.4,.2,.1]); static=series([.5]*6); noise=series([.1,.9,.1,.9,.1,.9]); noise2=series([.9,.1,.9,.1,.9,.1])
        self.assertGreater(learning.progress,.1); self.assertEqual(static.progress,0.); self.assertEqual(noise.progress,0.); self.assertEqual(noise2.progress,0.)
    def test_E06_prediction_coverage_unknown_and_target_reset(self):
        s=State((Node('A',('a',),base=.5,activation=.5),))
        one=assimilate(s,[Observation(1,'p1',node='A',kind='prediction',target='task',error=.8)])
        self.assertIsNone(one.nodes[0].progress)
        missing=assimilate(one,[Observation(2,'gap',node='A',kind='unknown',error=0.)])
        self.assertEqual(missing.nodes,one.nodes)
        known=assimilate(missing,[Observation(3,'p2',node='A',kind='prediction',target='task',error=.4),Observation(4,'p3',node='A',kind='prediction',target='task',error=.1)])
        self.assertGreater(known.nodes[0].progress,0.)
        switched=assimilate(known,[Observation(5,'other',node='A',kind='prediction',target='other',error=0.)])
        self.assertEqual(switched.nodes[0].samples,1); self.assertIsNone(switched.nodes[0].progress)
        with self.assertRaises(ValueError): Observation(6,'not-observed',node='A',kind='prediction',target='other',error=None)
    def test_E07_counterfactual_forecast_and_hard_gate(self):
        p=Profile(); s=State((Node('A',('a',),base=.9,activation=.9),),load=.9,risk=.1,occupancy=1.,watermark=4)
        rest=forecast(s,120.,0.,profile=p); active=forecast(s,120.,1.,profile=p)
        self.assertEqual(s.load,.9); self.assertEqual(s.elapsed,0.)
        self.assertEqual(rest.watermark,s.watermark)
        self.assertLess(regulation_cost(rest,p),regulation_cost(active,p))
        actual=advance(replace(s,occupancy=0.),120.,profile=p)
        self.assertEqual(actual,rest)
        self.assertEqual(nominate(rest,(Option('A','A',('a',),cost=0.,allowed=False),),p),())
        self.assertEqual(nominate(rest,(Option('A','A',('wrong-source',),cost=0.),),p),())
        self.assertIsNone(regulation_cost(State(),p))
    def test_E08_replay_partition_bounded_and_source_revoke(self):
        p=Profile(); s=State((Node('A',('a',),base=.2,activation=.8,saturation=.9),Node('B',('b',),base=.2)),load=.8,occupancy=.1)
        graph=(Edge('A','B',1.,('ab',)),Edge('B','A',1.,('ba',)))
        one=advance(s,1800.,graph,p); chunks=s
        for _ in range(60): chunks=advance(chunks,30.,graph,p)
        self.assert_numeric_close(one,chunks)
        finer=advance(s,1800.,graph,replace(p,max_step=1.))
        for a,b in zip(one.nodes,finer.nodes): self.assertLess(abs(a.activation-b.activation),.02)
        long=advance(one,MAX_DT,graph,p)
        for n in long.nodes:
            self.assertTrue(0<=n.activation<=1 and 0<=n.saturation<=1)
            self.assertAlmostEqual(n.activation,.2/(1-p.beta),places=3)
        self.assertAlmostEqual(long.load,.1,places=10)
        for dt in (-1,float('nan'),MAX_DT+1):
            with self.assertRaises(ValueError): advance(s,dt,graph,p)
        self.assertEqual(advance(s,0.,graph,p),s)
        revoked=sync_nodes(one,(Node('A',('a-revised',),base=.1,activation=.1),))
        self.assertEqual(revoked.nodes,(Node('A',('a-revised',),base=.1,activation=.1),))
        self.assertEqual(nominate(revoked,(Option('stale','A',('a',),cost=0.),),p),())
