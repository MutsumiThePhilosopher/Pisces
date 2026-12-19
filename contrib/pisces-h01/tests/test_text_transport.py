"""A character straddling jq's raw input boundary must survive all H01 stages."""
import json
import subprocess
import uuid

from support import Case
from pisces_h01 import attention
from pisces_h01.codec import Rejected
from sandbox import wake


class TextTransport(Case):
    def test_T08_T10_T12_large_unicode_prompt_and_feedback(self):
        n = self.native
        n.env["HEADLONG_H01_COGNITION"] = "1"
        ref, sid = [str(uuid.uuid4()) for _ in range(2)]
        block = attention.render(sid, [], dict(ref=ref, edition=3,
            book={"title":"Stargazing", "summary":"云𐐀🌍é海"*59}))
        selection = dict(step_id=sid, kind="h01.attention.selected",
                         payload=dict(library_ref=ref, block_hash=attention.sha(block)))
        # Test the whole pipe with different alignments, including a 4-byte
        # scalar, JSON quotes, line breaks, and a real privacy-filter match.
        for k in range(4):
            with self.subTest(alignment=k):
                prefix = "x"*k + "汉"*8200 + " 🐟e\u0301\n"
                body = prefix + block + "\n" + "夜空🌔"*1024 + "\n"
                process = subprocess.run(["bash", "-c", 'source "$1"; prompt_redact "$(cat)"',
                    "redact", str(n.repo/"thinkers/_lib/common.sh")],
                    env=n.env, capture_output=True, check=True, text=True, timeout=20,
                    input=body+"card: 1234-5678-1234-5678")
                self.assertTrue(process.stdout.startswith(body))
                self.assertIn("<redacted:card>", process.stdout)
                self.assertNotIn("1234-5678", process.stdout)
                root = n.append("prompt", content=process.stdout)
                feedback = "观测☄\n"*2400 + "🍀"
                n.append("shell-output", stdout=feedback, exit=0)
                messages = json.loads(n.call("context","--head","0","--tail","1","--pin",root,
                      "--user-types","prompt,shell-output","--full-types","prompt,shell-output").stdout)
                self.assertEqual(len(messages), 1)
                self.assertIn(process.stdout, messages[0]["content"])
                self.assertIn(feedback, messages[0]["content"])
                wake.verify_context(dict(messages=messages), [selection], ref, 3)
                messages[0]["content"] = messages[0]["content"].replace("云", "\ufffd\ufffd", 1)
                with self.assertRaises(Rejected):
                    wake.verify_context(dict(messages=messages), [selection], ref, 3)
