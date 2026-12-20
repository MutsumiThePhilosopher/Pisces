"""Round trips for multibyte native text. Includes records spanning jq 1.7 read boundaries."""
import hashlib
import json
import subprocess

import os
from pathlib import Path

from support import Case
from sandbox.profile import install
from pisces_h01 import budget


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class History(Case):
    def test_T09_long_local_trigger_and_inner_context(self):
        n=self.native
        install(n,self.control)
        budget.create(self.control.directory,"offline-h01",max_calls=2,max_seconds=60,max_output=8192)
        n.env.update(OFFLINE_MODE="no-reply",HEADLONG_H01_NATIVE_HISTORY="1",
                     HEADLONG_H01_CONTEXT_TARGET="524288",RESPONDER_PERSON_NOTES="0")
        for i in range(14):
            n.append("thought",source="monolith",content=f"earlier local entry {i}.")
        message="first\n"+("direct question 🪻\t"*8200)+"last\n"
        sid=n.append("message",source="chat",content=message,**{"from":"peer","to":n.name})
        step=n.rows("message")[-1]
        self.assertEqual(step["step_id"],sid)
        self.assertGreater(len(message.encode()),131072)
        path=Path(n.env["THINKERS_DIR"])/"responder/step"
        proc=n.call(str(path),data=json.dumps(step))
        self.assertNotIn("Argument list too long",proc.stderr)
        rec,=n.requests("responder")
        self.assertEqual(sha(rec["messages"][-1]["content"]),sha(message))
        self.assertEqual(sum(m["content"]==message for m in rec["messages"]),1)
        for i in range(14):
            self.assertIn(f"earlier local entry {i}.",rec["messages"][-2]["content"])
        self.assertEqual(n.rows("message"),[step])
        if "H01_EVIDENCE" in os.environ:
            (Path(os.environ["H01_EVIDENCE"])/"local-responder.json").write_text(
                json.dumps(rec,ensure_ascii=False,sort_keys=True))

    def test_native_show_filter_tree_and_history(self):
        n=self.native
        n.env["HEADLONG_H01_COGNITION"]="1"
        n.env["HEADLONG_H01_NATIVE_HISTORY"]="1"
        peer="peer"
        bodies=[]
        steps=[]
        from sandbox.slack_api import safe_text
        for shift in range(9):
            # Valid under the per-message character and byte maxima.
            body="a"*shift+"历史📒"*389
            if shift>=6:
                # Transport JSON escapes the quotation marks, so a legal
                # message may still cross a raw-reader buffer boundary.
                body="r"*shift+'"'*450+"林"*1100
            safe_text(body)
            bodies.append(body)
            steps.append(n.append("message",source="chat",content=body,**{"from":peer,"to":n.name}))
        # Earlier local (non-Slack) history may be larger than a permitted
        # Slack message. Build an authentic old projection, never edit a line.
        bodies.append("2020 "+("见闻✉️"*2400)+"end")
        steps.append(n.append("message",source="chat",content=bodies[-1],**{"from":peer,"to":n.name}))
        n.env.pop("HEADLONG_H01_COGNITION")
        n.env.pop("HEADLONG_H01_NATIVE_HISTORY")
        original=json.loads(n.call("chat","history","--with",peer,"-n","30","--json").stdout)
        self.assertTrue(original[-1]["content"].endswith("[truncated]"))
        n.env["HEADLONG_H01_COGNITION"]="1"
        n.env["HEADLONG_H01_NATIVE_HISTORY"]="1"
        irregular="".join(("\t🌿\n  你好\\\"☔️\r"+str(i)+"\n")*3 for i in range(2100))
        sid=n.append("thought",source="monolith",content=irregular)
        on_disk=sha(n.log.read_text())
        line=subprocess.check_output(["traj","show",sid,"--full","--field","content"],
                                     env=n.env,cwd=n.home,timeout=30)
        self.assertEqual(sha(line.decode()),sha(irregular+"\n"))
        self.assertEqual(sha(json.loads(n.call("traj","show",sid,"--full").stdout)["content"]),sha(irregular))
        for flags in ([],["--recursive"]):
            stream=n.call("traj","tail","--full-scan","--raw","-n",str(len(bodies)),
                          "--filter","type=message",*flags).stdout
            actual=[json.loads(entry) for entry in stream.splitlines()]
            self.assertEqual([v["step_id"] for v in actual],steps)
            self.assertEqual([sha(v["content"]) for v in actual],list(map(sha,bodies)))
        rows=json.loads(n.call("chat","history","--with",peer,"-n","30","--json").stdout)
        self.assertEqual([v["step_id"] for v in rows],steps)
        self.assertEqual([sha(v["content"]) for v in rows],list(map(sha,bodies)))
        self.assertEqual(sha(n.log.read_text()),on_disk)
        again=json.loads(n.call("chat","history","--with",peer,"-n","30","--json").stdout)
        self.assertEqual(rows,again)
        self.assertEqual(sha(n.log.read_text()),on_disk)
