"""Authority and sealed launch tests. No credential, route, live unit or account."""
from datetime import date, timedelta
import hashlib
from io import BytesIO
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from pisces_h01.codec import canonical, millis, parse, Rejected
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.tariff import catalog
from sandbox import deep_trial as trial
from sandbox.native import BASE


class Limits(unittest.TestCase):
    def test_separate_unfenced_final_never_passes_by_file_contents_alone(self):
        """The controller must see a successful native completion as well as both results."""
        import asyncio
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from deep_fixture import chat
        from test_managed_native import bash
        original=trial.demo
        def split(meta,body,number,seed):
            if number<3:
                return original(meta,body,number,seed)
            _,a,b=trial.material(seed)
            answer=bash("printf %s "+a+"."+b+" > answer") if number==3 else "FINAL"
            return chat(answer,stream=meta["profile"]=="tools")
        with tempfile.TemporaryDirectory() as folder, patch.object(trial,"demo",split), \
             redirect_stdout(StringIO()):
            rc=asyncio.run(trial.study(Path(folder),uuid4(),False))
            data=parse((Path(folder)/"report").read_bytes(),65536)
        self.assertEqual((rc,data["status"],data["external"]),(4,"PARTIAL",False))
        self.assertEqual([r["mode"] for r in data["results"]],["tools","text"])
        for case in data["results"]:
            item=case["result"]
            self.assertTrue(item["first_used"] and item["pair_used"] and item["stopped"])
            self.assertEqual((item["units"],item["finish"],item["code"]),(4,"proposal_rejected",78))

    def test_D06_D07_explicit_ceiling_duplicate_and_time(self):
        with tempfile.TemporaryDirectory() as folder:
            profile=trial.config("text",False)
            g=trial.grant(uuid4(),millis()+450000,profile)
            owner=trial.Authority(Path(folder),g,profile,False,time.monotonic()+200,"a"*64)
            body=canonical(dict(model="deepseek-flash",messages=[dict(role="system",content="operator"),
                        dict(role="user",content="Synthetic and random")],stream=False,
                        max_tokens=4096,reasoning_effort="max",thinking=dict(type="enabled"))).encode()
            m=dict(unit=uuid4(),profile="text",wire=hashlib.sha256(body).hexdigest(),
                   grant=g.fingerprint,options=dict(stream=False,enabled=False,max_tokens=4096,effort="max"))
            with self.assertRaises(Rejected):
                owner.validate(dict(m,grant="0"*64),body)
            for k in range(5):
                m["unit"]=uuid4()
                owner.validate(m,body)
                if not k:
                    with self.assertRaisesRegex(Rejected,"budget_or_reuse"):
                        owner.validate(m,body)
            self.assertEqual(owner.credit,819200)
            self.assertEqual(len(owner.rows),5)
            with self.assertRaisesRegex(Rejected,"cap"):
                owner.validate(dict(m,unit=uuid4()),body)
            other=trial.Authority(Path(folder),g,profile,False,time.monotonic()-1,"a"*64)
            with self.assertRaisesRegex(Rejected,"cap"):
                other.validate(m,body)
            self.assertEqual(len(other.rows),0)
            self.assertNotIn("Synthetic and random","".join(p.read_text() for p in Path(folder).iterdir()))
            checked_utc = catalog()["checked_utc"]
            checked = date.fromisoformat(checked_utc)
            self.assertEqual(catalog(today=checked)["checked_utc"], checked_utc)
            self.assertEqual(catalog(today=checked + timedelta(days=6))["checked_utc"], checked_utc)
            for age in (-1, 7):
                with self.assertRaisesRegex(Rejected, "refresh_provider_quote"):
                    catalog(today=checked + timedelta(days=age))

    def test_systemd_scope_no_secret_or_endpoint_from_model(self):
        self.assertEqual(wire.HOST,"api.deepseek.com")
        self.assertEqual(wire.ROUTE,"/chat/completions")
        argv=wire.unit_command(20)
        self.assertIn("NoNewPrivileges=yes",argv)
        self.assertIn("ProtectHome=yes",argv)
        self.assertIn("DynamicUser=yes",argv)
        self.assertIn("LoadCredential=deepseek:/etc/pisces-h01/deepseek.credential",argv)
        self.assertEqual(argv[-1],str(BASE/"deploy/deepseek-unit"))
        self.assertFalse(any("Bearer" in x or "https://" in x for x in argv))
        with self.assertRaises(Rejected):
            wire.material()
        result=subprocess.run(argv[-1:],input=b"",capture_output=True,timeout=6)
        self.assertNotEqual(result.returncode,0)
        self.assertFalse(result.stdout)
        with self.assertRaises(Rejected):
            wire.read(BytesIO(wire.encode(b"M",{"v":42})[:-1]))
        with self.assertRaises(Rejected):
            wire.encode(b"B",b"x"*(wire.LIMIT+1))

    def test_D02_D03_one_shot_controller_no_nested_userns(self):
        cmd=[str(BASE/"deploy/deepseek-study"),"--offline"]
        result=subprocess.run(cmd,capture_output=True,timeout=165)
        self.assertEqual(result.returncode,0,result.stdout[-480:])
        data=parse(result.stdout,65536)
        self.assertTrue(data["synthetic"])
        self.assertFalse(data["external"])
        self.assertEqual(data["status"],"PASS")
        self.assertEqual([r["mode"] for r in data["results"]],["tools","text"])
        for r in data["results"]:
            self.assertEqual(r["status"],"PASS")
            self.assertEqual(r["result"]["units"],3)
            self.assertTrue(r["result"]["pair_used"])
            self.assertEqual(r["reserve_micro"],491520)
            self.assertIsNone(r["billed"])
            last=r["wire"][-1]["history"]
            self.assertEqual(last["opaque"],2 if r["mode"]=="tools" else 0)
            self.assertGreater(last["toolless"],0)
        if os.getenv("H01_EVIDENCE"):
            (Path(os.environ["H01_EVIDENCE"])/"sealed-ds.json").write_bytes(result.stdout)
