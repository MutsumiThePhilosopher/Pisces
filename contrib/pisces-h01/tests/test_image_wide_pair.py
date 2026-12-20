"""Near-512K synthetic input on the actual adapter codecs, without shell or egress."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

from continuity_fixture import AsyncCase, Provider, invoke
from deep_fixture import HTTP, chat
from test_app_session import Local
from test_image_provider_wire import image_view
from test_window_ladder import label, read_rpc, synthetic, workload
from pisces_h01 import meter
from pisces_h01.codec import canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend, MIXED, window
from pisces_h01.continuity.providers.codex_session import Codex
from pisces_h01.continuity.providers.compat import Ephemeral
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class WideImagePair(AsyncCase):
    def test_formal_adapter_shapes_keep_evidence_near_512k(self):
        profiles = dict(codex=window(Backend("codex", "gpt-offline-terra", "codex_ephemeral",
                                              8, ("synthetic",), max_output=10000)),
                        deepseek=companion(4, "synthetic", target=meter.TARGET))

        async def run(j, t, g, p):
            ts = Threads(j)
            src = ts.open("tide catalogue", delta={"note": "Tide catalogue: prior western reading."})
            ref = ts.get(src)[1].ref
            captures, results = [], {}
            folder = Path(tempfile.mkdtemp(dir=self.home))
            system = (Path(__file__).resolve().parents[1] /
                      "thinkers/continuous/shellm.md").read_text().rstrip("\n")
            stub = synthetic(folder, ["Classification complete."], captures)
            http = HTTP([chat("Synthetic finding recorded."), chat("New instrument noted.")])
            g.providers["codex"] = Ephemeral(g.grant, dict(namespace=stub), None)
            g.providers["deepseek"] = DeepSeek(profiles["deepseek"], http)

            for lane in profiles:
                markers = [label() for _ in range(3)]
                paragraph = workload(lane, 512, markers)
                thread = ts.open("tide catalogue")
                item = invoke(thread, body=paragraph)
                item = replace(item, native=dict(item.native, system=system), preferred_backend=lane)
                result = await g.submit(item)
                self.assertTrue(result.usable, (lane, result.receipt.reason))
                unit = j.get("unit", result.id, required=True).data
                if lane == "codex":
                    rpc, transport_bytes = read_rpc(captures[0])
                    outer = dict(input=json.loads(rpc[1]["params"]["input"][0]["text"]))
                else:
                    packet, = http.calls
                    outer = json.loads(packet["messages"][-1]["content"])
                    transport_bytes = len(canonical(packet).encode())
                cards = image_view(outer)
                self.assertTrue(any(row["kind"] == "recall" and ref in row["refs"] for row in cards))
                self.assertTrue(all(word in canonical(outer) for word in markers))
                measured = result.receipt.wire()["protocol"]["capacity"]
                self.assertEqual(measured["target_tokens"], meter.TARGET)
                self.assertTrue(measured["fits"] and measured["estimated"])
                self.assertGreater(measured["safe_total_tokens"], meter.TARGET * .95)
                self.assertGreater(transport_bytes, 1024 * 1024)
                self.assertEqual(unit["accounting"], "known")
                results[lane] = dict(transport_bytes=transport_bytes, local_measure=measured,
                                     signed_recall=True, anchors=3)

                if lane == "deepseek":
                    # Same native segment and stable prefix. New input must
                    # append without serializing the long record twice.
                    added = "New sample: a west-facing marker."
                    next_item = replace(item, native=dict(item.native, messages=[
                        *item.native["messages"], {"role": "user", "content": added}]))
                    after = await g.submit(next_item)
                    self.assertTrue(after.usable, after.receipt.reason)
                    first, second = http.calls
                    self.assertEqual(first["messages"], second["messages"][:len(first["messages"])])
                    text = canonical(second["messages"])
                    self.assertIn(added, text)
                    self.assertTrue(all(text.count(word) == 1 for word in markers))
                    check = after.receipt.wire()["protocol"]
                    self.assertIsNone(check["rollover"])
                    self.assertGreater(check["prefix"]["reused_content_tokens"], 450000)
                    self.assertTrue(check["capacity"]["fits"] and check["capacity"]["estimated"])
                    results[lane]["warm_prefix_tokens_local"] = check["prefix"]["reused_content_tokens"]

            self.assertFalse(p.calls or g.ledger.pending() or j.items("action") or j.items("reply"))
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            if folder := os.environ.get("H01_EVIDENCE"):
                (Path(folder) / "image-wide-pair.json").write_text(
                    canonical(dict(external=False, remote_token_measurement=False, providers=results))+"\n")

        self.drive(run, calls=8, receive=10000, profile=profiles["codex"],
                   extra=(Provider(profiles["deepseek"]),), paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True).window(), options=dict(workspace=True))

    def test_alternate_stdio_adapter_reports_legacy_byte_rejection(self):
        profile = window(Backend("codex", "gpt-offline-terra", "codex_ephemeral",
                                 4, ("synthetic",), max_output=10000))

        async def run(j, t, g, p):
            local = Local(self.home)
            local.mode("period")
            g.providers["codex"] = Codex(profile, local)
            body = workload("codex", 512, [label() for _ in range(3)])
            out = await g.submit(invoke(t, body=body))
            self.assertFalse(out.usable)
            self.assertEqual(out.receipt.reason, "protocol_budget")
            limits = out.receipt.wire()["protocol"]["context_budget"]
            self.assertGreater(limits["wire_bytes"], limits["max_input_bytes"])
            self.assertEqual(limits["max_input_bytes"], meter.TARGET)
            unit = j.get("unit", out.id, required=True).data
            self.assertTrue(unit["manifest"]["capacity"]["fits"])
            self.assertFalse(unit.get("presented") or local.calls("turn/start"))

        self.drive(run, profile=profile, calls=4, receive=10000,
                   scheduling=Scheduling(image_cognition=True).window())
