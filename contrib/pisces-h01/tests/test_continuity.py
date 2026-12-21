"""A manual local message must neither spend nor restart the previous interval."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from native import BASE
from pisces_h01 import budget, library
from sandbox import interval, vault


class Continuity(unittest.TestCase):
    def invoke(self, name, op, slot, *args, data=b"", rc=0):
        p=subprocess.run([BASE/"deploy"/name,op,slot,*args],input=data,capture_output=True,timeout=110)
        self.assertEqual(p.returncode,rc,(p.stdout[:600],p.stderr[:120]))
        self.assertNotIn(b"Sample private text",p.stdout+p.stderr)
        self.assertNotIn(b"My draft",p.stdout+p.stderr)
        return json.loads(p.stdout if p.stdout else p.stderr)

    def test_T02_T08_T09_T10_T11_private_continuity_after_closed_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"alone"
            source=Path(tmp)/"alone.interval"
            end=(datetime.now(timezone.utc)+timedelta(seconds=590)).strftime("%Y-%m-%dT%H:%M:%SZ")
            result=self.invoke("pisces-night","--offline",slot,end,data=b"My draft")
            self.assertEqual(result["completed"],1)
            versions=slot/"checkpoints"
            original=next(versions.glob("v1/ids/pisces/trajectories/*/trajectory.jsonl"))
            initial=original.read_bytes()
            snapshots={p.name:p.read_bytes() for p in source.iterdir()}
            review=self.invoke("pisces-review","--verify",slot)
            self.assertEqual(review["reconciled"]["dialogs"],0)
            msg=b'{"text":"Sample private text."}'
            def reply(rc=0):
                return self.invoke("local-run","--offline-dialog",slot,data=msg,rc=rc)
            (source/"closed").rename(source/"not-closed")
            self.assertFalse(reply(2)["ok"])
            (source/"not-closed").rename(source/"closed")
            interval.control(source,"pause")
            self.assertFalse(reply(2)["ok"])
            interval.control(source,"resume")
            self.assertFalse(self.invoke("local-run","--offline-resume",slot,data=msg,rc=2)["ok"])
            self.assertFalse(self.invoke("pisces-wake","--offline-resume",slot,rc=2)["ok"])
            self.assertFalse((slot/"incomplete").exists())
            card = dict(title="小镇的雨季", summary="翻开这一页，看看几场雨中的街道。",
                        starts=[dict(topic="第一场雨", page=1)])
            def install(digest, rc=0):
                raw = json.dumps(dict(sha256=digest, card=card), ensure_ascii=False).encode()
                return self.invoke("pisces-shelf", "--install", slot, data=raw, rc=rc)
            self.assertFalse(install("d"*64, 2)["ok"])
            self.assertFalse((slot/"book-card.json").exists())
            card["starts"][0]["page"] = 2
            self.assertFalse(install(library.digest("My draft"), 2)["ok"])
            card["starts"][0]["page"] = 1
            self.assertTrue(install(library.digest("My draft"))["assigned"])
            self.assertEqual(self.invoke("pisces-shelf", "--status", slot)["checkpoints"], 1)
            self.assertEqual(original.read_bytes(), initial)
            response=reply()
            self.assertEqual(response["mode"],"offline_dialog")
            self.assertEqual(response["provider_turns"],0)
            r=response["result"]
            self.assertEqual(r["decision"],"replied")
            self.assertTrue(r["reply_text"].startswith("Local receipt."))
            self.assertTrue(r["replay_matches"] and r["ledger_matches"] and r["drained"])
            self.assertTrue(r["stopped"] and r["paused"] and not r["sent_external"])
            self.assertEqual(r["prior_steps"],len(initial.splitlines()))
            newer=versions/"v2"
            identity=newer/"ids/pisces"
            log=next(identity.glob("trajectories/*/trajectory.jsonl"))
            self.assertTrue(log.read_bytes().startswith(initial))
            new_steps=[json.loads(line) for line in log.read_bytes()[len(initial):].splitlines()]
            offers=[s for s in new_steps if s.get("kind")=="h01.library.offered"]
            self.assertEqual(len(offers),1)
            meta=offers[0]["payload"]
            self.assertTrue(meta["dialog"] and not meta["first"])
            self.assertEqual((meta["edition"],meta["sources"]),(2,[]))
            self.assertEqual(meta["book"], card)
            self.assertTrue(any(s["type"] == "prompt" and card["summary"] in s.get("content", "")
                                and "pisces-h01 shelf info" in s["content"] for s in new_steps))
            for query in ("shelf info", "shelf list"):
                visible=library.library_command(query, [], identity/"library")
                self.assertEqual(visible["book"],card)
                self.assertEqual(visible["draft_status"],"unchanged_since_first_listing")
                self.assertNotIn("edition",visible)
            self.assertFalse(self.invoke("pisces-shelf", "--clear", slot)["assigned"])
            self.assertEqual(library.library_command("shelf info", [], identity/"library")["book"], card)
            self.assertEqual((identity/"workdir/MyNotes.md").read_text(),"first\nresumed\n")
            self.assertTrue(list((identity/"memories").glob("*_person-local-operator.md")))
            self.assertTrue((newer/"private/closed-1.sqlite").is_file())
            self.assertTrue(budget.snapshot(newer/"private")["paused"])
            self.assertEqual(original.read_bytes(),initial)
            self.assertEqual({p.name:p.read_bytes() for p in source.iterdir()},snapshots)
            post=self.invoke("pisces-review","--verify",slot)
            self.assertTrue(post["verified"] and post["closed"])
            self.assertEqual((post["reconciled"]["dialogs"],post["reconciled"]["dialog_calls"]),(1,r["calls"]))
            self.assertEqual((post["completed"],post["reserved"],post["reconciled"]["metered"]),(1,2,2))
            self.assertEqual(review["history"],post["history"])
            self.assertEqual(post["reconciled"]["note_bytes"],len(b"first\n"))
            self.assertEqual(review["reconciled"]["note_bytes"],post["reconciled"]["note_bytes"])
            self.assertEqual(vault.generation(versions),2)
            receipt=slot/"dialog-02.json"
            self.assertNotIn(msg,receipt.read_bytes())
            receipt.rename(slot/"unaccounted")
            self.assertFalse(self.invoke("pisces-review","--verify",slot,rc=4)["verified"])
            (slot/"unaccounted").rename(receipt)
            interval.control(source,"stop")
            self.assertFalse(reply(2)["ok"])
            self.assertFalse((slot/"incomplete").exists())
            self.assertEqual(vault.generation(versions),2)

    def test_T09_T11_separate_follow_up_without_a_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot = Path(tmp)/"one"
            grant = Path(tmp)/"one.interval"
            self.invoke("pisces-night","--offline",slot,"--once",data=b"My draft")
            meta = dict(sha256=library.digest("My draft"),
                        card=dict(title="A hidden coast",summary="An account from one visitor.",
                                  starts=[dict(topic="An island",page=1)]))
            self.invoke("pisces-shelf","--install",slot,data=json.dumps(meta).encode())
            old={p.name:p.read_bytes() for p in grant.iterdir()}
            def wake(rc=0):
                return self.invoke("pisces-wake","--offline-follow",slot,rc=rc)
            self.invoke("pisces-wake","--offline-follow",slot,"--allow-public",rc=2)
            interval.control(grant,"pause")
            self.assertFalse(wake(2)["ok"])
            interval.control(grant,"resume")
            result=wake()
            self.assertTrue(result["verified"])
            self.assertEqual(result["outcome"],"recorded_wakes")
            self.assertEqual(result["provider_turns"],0)
            self.assertEqual(result["checkpoint"],2)
            self.assertEqual(result["result"]["counts"]["message"],0)
            self.assertTrue(result["result"]["complete"])
            self.assertNotIn("An island",(slot/"follow-02.json").read_text())
            review=self.invoke("pisces-review","--verify",slot)
            self.assertEqual(review["checkpoints"],1)
            metrics=review["reconciled"]
            self.assertEqual(result["reconciled"],metrics)
            self.assertEqual([metrics[k] for k in ("dialogs","follows","follow_calls","follow_recorded",
                "public_attempts","public_ok","book_presentations")],[0,1,2,1,0,0,1])
            self.invoke("local-run","--offline-dialog",slot,data=b'{"text":"A new private conversation"}')
            more=self.invoke("pisces-review","--verify",slot)["reconciled"]
            self.assertEqual([more[k] for k in ("dialogs","follows","book_presentations")],[1,1,2])
            record=slot/"follow-02.json"
            body=record.read_bytes()
            changed=json.loads(body)
            changed["counts"]["thought"]+=1
            record.write_text(json.dumps(changed))
            self.assertFalse(self.invoke("pisces-review","--verify",slot,rc=4)["verified"])
            self.assertFalse(wake(2)["ok"])
            self.assertFalse((slot/"incomplete").exists())
            record.write_bytes(body)
            self.assertEqual(old,{p.name:p.read_bytes() for p in grant.iterdir()})
            interval.control(grant,"stop")
            self.assertFalse(wake(2)["ok"])
            self.assertFalse((slot/"incomplete").exists())
            self.assertEqual(vault.generation(slot/"checkpoints"),3)
