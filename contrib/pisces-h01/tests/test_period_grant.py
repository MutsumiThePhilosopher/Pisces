"""Grant checks use no real identity, network, external token or model."""
from dataclasses import asdict
import json
import os
import subprocess
import unittest

from native import BASE
from pisces_h01 import limits
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Grant
from sandbox import period_grant as policy, sealed


class ForegroundGrant(unittest.TestCase):
    def setUp(self):
        self.now=1800000000
        self.report=dict(guard_digest=hashed(uuid4()),prefix=dict(sha256=hashed(uuid4())),
                         generation=48,remaining_snapshots=48,personal=True,ready=True)
        self.input=dict(schema=policy.LIVE_VERSION,id=uuid4(),guard=self.report["guard_digest"],
              prefix=self.report["prefix"]["sha256"],generation=48,until=self.now+10800,
              requests=180,rounds=36,model=policy.LIVE,max_output=10000,idle=300,reply_parts=3,
              followups=True,initiative_limit=3,coalesce_ms=350,public_reads=1,concurrency=1,
              retention="existing-private-slot",paired_only=True,allow="one-period-with-existing-chatgpt")

    def check(self, *, report=None, pin=policy.LIVE, installed=False, data=None, reads=1,
              controls=limits.Limits()):
        return policy.validate(data or self.input,report or self.report,pin,controls,self.now,
                               policy_installed=installed,reads=reads)

    def test_C14_M06_M10_M13_high_max_immutable_foreground_authority(self):
        g=self.check()
        self.assertEqual(g,Grant.load(json.loads(json.dumps(asdict(g)))))
        self.assertEqual((g.duration_ms,g.until_ms),((10800-90)*1000,(self.now+10800-90)*1000))
        self.assertEqual(g.choices("codex","monolith"),dict(
              effort="max",receive=10000,inactivity_ms=300000))
        self.assertEqual(g.choices("codex","responder"),dict(
              effort="high",receive=2048,inactivity_ms=63000))
        self.assertEqual(g.rest_ms,300000)
        self.assertEqual((g.max_outstanding,g.calls,g.rounds,g.paired_dm,g.followups,
              g.reply_parts,g.initiative_limit,g.coalesce_ms),(1,180,36,True,True,3,3,350))
        self.assertFalse(g.steering or g.auxiliary)
        self.assertEqual(set(g.backends),{"codex"})
        self.assertEqual(g.profiles[0].domains,policy.PRIVATE)
        self.assertEqual(g.profiles[0].mode,"codex_ephemeral")
        info=policy.describe(g)
        self.assertTrue(info["ok"] and info["paired_only"])
        self.assertFalse(info["new_calls"] or info["started"] or info["new_effects"] or
                         info["automatic_resume"] or info["network_checked"])
        self.assertEqual(self.check(data=dict(self.input,public_reads=0),reads=0).web_reads,0)
        self.assertEqual(g,self.check(installed=True,
                  controls=limits.Limits(shared_max_output=10000,shared_timeout=300)))

    def test_C14_M10_M12_privacy_policy_and_expected_prefix(self):
        for k,v in dict(schema="past",id="../grant",guard=hashed(uuid4()),prefix=hashed(uuid4()),
             generation=47,until=self.now+10801,requests=181,rounds=37,model="deepseek-chat",
             max_output=15001,idle=301,reply_parts=4,followups=1,initiative_limit=7,
             coalesce_ms=5001,public_reads=2,concurrency=2,retention="external",
             paired_only=False,allow=True,tool="shell",destination="another",resume=True).items():
            with self.subTest(k=k),self.assertRaises(Rejected):
                self.check(data=dict(self.input,**{k:v}))
        self.assertEqual(self.check(data=dict(self.input,max_output=15000)).receive,15000)
        with self.assertRaises(Rejected):
            self.check(data=dict(self.input,max_output=10001),installed=True,
                       controls=limits.Limits(shared_max_output=10000,shared_timeout=300))
        for k in policy.KEYS:
            with self.subTest(missing=k),self.assertRaises(Rejected):
                self.check(data={name:v for name,v in self.input.items() if name!=k})
        for data in [dict(self.input,until=self.now+210),dict(self.input,requests=False)]:
            with self.assertRaises(Rejected):
                self.check(data=data)
        for opts in [dict(pin="gpt-other"),dict(reads=0),dict(installed=True),
                     dict(report=dict(self.report,ready=False)),dict(report=dict(self.report,personal=False)),
                     dict(report=dict(self.report,remaining_snapshots=0))]:
            with self.assertRaises(Rejected):
                self.check(**opts)

    def test_M14_no_unprivileged_live_entry(self):
        self.assertNotEqual(os.geteuid(),0)
        for mode in ("--check-terra","--allow-terra","--supervise"):
            p=subprocess.run([BASE/"deploy/pisces-continuity",mode,"sample"],
                        env=sealed.BASE_ENV,capture_output=True,input=json.dumps(self.input).encode())
            self.assertEqual(p.returncode,4)
            self.assertFalse(p.stdout)
            self.assertFalse(json.loads(p.stderr)["automatic_resume"])
            self.assertNotIn(self.input["guard"].encode(),p.stderr)

    def test_C13_M07_last_window_is_admission_only(self):
        from pisces_h01.continuity.policy import Controls
        g=self.check()
        # Deadlines already exclude 90 s for archive and reconciliation.
        tick=[g.until_ms-318000]
        ctrl=Controls(g,now=lambda:tick[0],monotonic=lambda:0)
        self.assertTrue(ctrl.room("monolith"))
        self.assertTrue(ctrl.room("responder"))
        tick[0]+=1500
        self.assertFalse(ctrl.room("monolith"))
        self.assertTrue(ctrl.room("responder"))
        ctrl.check("monolith")  # active progress remains legitimate
        tick[0]=g.until_ms-79000
        self.assertFalse(ctrl.room("responder"))
        ctrl.check("responder")
        tick[0]=g.until_ms
        with self.assertRaises(Rejected):
            ctrl.check("responder")
