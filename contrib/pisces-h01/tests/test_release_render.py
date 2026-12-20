"""Capture paired, sealed synthetic requests without adding a production trace path."""
from collections import Counter
import hashlib
import io
import secrets
import zipfile

from deep_fixture import chat,call
from sandbox import originals
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import canonical
from pisces_h01.continuity.policy import Grant
from pisces_h01.continuity.providers import compat, secure_http
from sandbox import managed_period as owner, period_flash, sealed
from test_dual_vault import old_checkout, run
from test_period_mail import private_log


class ReleaseCapture(unittest.TestCase):
    def test_owl_mixed_50000_and_unmodified_ordinary(self):
        self.exercise(False)

    def test_direct_csv_and_xlsx_only_inside_explicit_readonly_job(self):
        self.exercise(True)

    def exercise(self, reading):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            slot = base/"slot"
            old = old_checkout(base)/"deploy/pisces-night"
            first = subprocess.run([old,"--offline",slot,"--once"], env=sealed.BASE_ENV,
                                   input=b"Two records describe the same shore.",
                                   capture_output=True,timeout=175)
            self.assertEqual(first.returncode, 0, first.stderr[-180:])
            original = private_log(slot, 1)
            cli = BASE/"deploy/pisces-continuity"
            for action in ("--extend-archive","--extend-image"):
                run([cli,action,slot],None,sealed.BASE_ENV)
            simulate = owner.Window.simulation
            terra = compat.Ephemeral.run
            flash = period_flash.Service.bind
            frames = []
            marker = secrets.token_hex(14)
            other = secrets.token_hex(7)
            packages = io.BytesIO()
            with zipfile.ZipFile(packages, "w") as z:
                z.writestr("xl/worksheets/sheet1.xml", "<worksheet><v>"+other+"</v></worksheet>")
            files = {"往事.csv":("\ufeffkey,record\r\nunknown,"+marker+"\r\n").encode(),
                     "workbook.xlsx":packages.getvalue()}
            obj = dict(schema=originals.SCHEMA, files=[dict(name=k,bytes=len(v),
                description="Earlier personal material",sha256=hashlib.sha256(v).hexdigest())
                for k,v in files.items()])

            def synthetic(window):
                simulate(window,terra_target_tokens=400000,autonomous_output=50000)
                if reading:
                    stream=io.BytesIO(canonical(obj).encode()+b"\n"+b"".join(files.values()))
                    p=window.p
                    p.carry["reading"]=originals.install(p.base,p.info,stream).stamp

            start=period_flash.Service.__init__

            def initialize(service, authority):
                start(service, authority)
                if not reading:
                    return
                self.assertFalse(service.external)
                respond=service.fixture.respond
                def first_job(body):
                    first=service.fixture.called==0
                    reply=respond(body)
                    if not first:
                        return reply
                    # The simulated model sees the catalogue, not either marker.
                    code="""python3 -I -S - <<'READ'
import csv, zipfile, pathlib, xml.etree.ElementTree as E, os
d=pathlib.Path('/lab/originals')
assert os.statvfs(d).f_flag & os.ST_RDONLY
assert sorted(p.suffix for p in d.iterdir())==['.csv','.xlsx']
for p in (d/'forbidden',d/'往事.csv'):
    try: p.open('wb')
    except OSError: pass
    else: raise RuntimeError
with (d/'往事.csv').open(encoding='utf-8-sig',newline='') as f:
    print(next(csv.DictReader(f))['record'])
with zipfile.ZipFile(d/'workbook.xlsx') as z:
    print(E.fromstring(z.read('xl/worksheets/sheet1.xml')).findtext('v'))
READ"""
                    return chat(tools=[call("sandbox_job",code)],opaque="volatile-protocol-test")
                service.fixture.respond=first_job

            async def capture_terra(adapter, packet, activity):
                self.assertEqual(adapter.grant.purpose, "synthetic")
                self.assertFalse(adapter.external)
                role = packet.envelope["role"]
                instructions, text = compat.render(packet,adapter.grant,False)
                result = await terra(adapter,packet,activity)
                frames.append(("codex",role,dict(baseInstructions=instructions,input=text,
                                receive=packet.envelope["receive"],effort=packet.envelope["effort"])))
                return result

            def capture_flash(service, request, body, profile, opts):
                self.assertFalse(service.external)
                self.assertEqual(service.a.grant.purpose, "synthetic")
                result = flash(service,request,body,profile,opts)
                self.assertEqual(result["profile"], secure_http.PAIRED_50K)
                doc = json.loads(body)
                self.assertEqual(doc["max_tokens"],50000)
                self.assertEqual(doc["reasoning_effort"],"max")
                self.assertTrue(all(row.get("reasoning_content") in (None,"volatile-protocol-test")
                                    for row in doc["messages"]))
                frames.append(("deepseek","monolith",doc))
                return result

            with patch.object(owner.Window,"simulation",synthetic), \
                    patch.object(period_flash.Service,"__init__",initialize), \
                    patch.object(compat.Ephemeral,"run",capture_terra), \
                    patch.object(period_flash.Service,"bind",capture_flash):
                owner.entry("offline-owl",str(slot))
            stats = run([cli,"--status",slot],None,sealed.BASE_ENV)
            path, = slot.glob("v2-*")
            grant = Grant.load(owner.read(path/"grant")["authority"])
            self.assertTrue(grant.managed_image)
            self.assertEqual(grant.scheduling.background,3)
            self.assertEqual([p.target for p in grant.profiles],[400000,524288])
            self.assertEqual([p.max_output for p in grant.profiles],[50000,50000])
            self.assertEqual(len(frames),stats["reserved"])
            self.assertEqual(stats["messages"]["simulated"],4)
            self.assertTrue(stats["archived"])
            self.assertFalse(stats["active"] or stats["unresolved"])
            self.assertTrue(private_log(slot,2).startswith(original))
            self.assertTrue(owner.read(path/"sealed")["replay_matches"])
            roles = Counter((lane,role) for lane,role,_ in frames)
            for key in (("codex","responder"),("codex","notes"),("codex","monolith"),
                        ("deepseek","monolith")):
                self.assertGreater(roles[key],0)
            for lane,role,data in frames:
                if lane=="codex":
                    self.assertEqual(data["receive"],50000 if role=="monolith" else 2048)
                    self.assertEqual(data["effort"],"max" if role=="monolith" else "high")
            flash_docs=[d for lane,_,d in frames if lane=="deepseek"]
            self.assertIn("paired_feedback",canonical(flash_docs[0]))
            self.assertIn("image_workspace",canonical(flash_docs[0]))
            self.assertTrue(any(m["role"]=="tool" for m in flash_docs[-1]["messages"]))
            if reading:
                first_context=canonical(flash_docs[0])
                self.assertIn("/lab/originals", first_context)
                self.assertIn("往事.csv", first_context)
                self.assertNotIn(obj["files"][0]["sha256"], first_context)
                self.assertNotIn(marker, first_context)
                self.assertNotIn(other, first_context)
                for value in (marker,other):
                    self.assertIn(value,canonical(flash_docs[1]))
                self.assertTrue(any("/lab/originals" in canonical(d)
                        for lane,role,d in frames if lane=="codex" and role=="monolith"))
                self.assertFalse(any("/lab/originals" in canonical(d)
                        for lane,role,d in frames if role=="responder"))
            else:
                self.assertNotIn("/lab/originals", canonical(frames))
            if os.environ.get("H01_EVIDENCE"):
                root=Path(os.environ["H01_EVIDENCE"])/("source-renders" if reading else "paired-renders")
                root.mkdir(exist_ok=True)
                for i,(lane,role,data) in enumerate(frames,1):
                    (root/f"{i:02d}-{lane}-{role}.json").write_text(canonical(data)+"\n")
