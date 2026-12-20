"""Offline audit code reads Git source only, and never interprets prompts."""
import json
import unittest
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit.scan import EXT, literals, role


class Sources(unittest.TestCase):
    def test_T01_code_and_data(self):
        python='def offer(v):\n    rules=[dict(description=f"""First line\n{v} end""")]\n    return rules\n'
        matches=list(literals("adapter.py",python))
        self.assertTrue(any(k=="f-string" and a==2 and b==3 and s=="offer.description"
                            and "{v}" in val for a,b,k,s,val in matches))
        data=json.dumps({"tools":[{"description":"Exact\nvalue"}]},indent=4)
        self.assertIn(("json","$.tools[0].description","Exact\nvalue"),
                      [m[2:] for m in literals("request.json",data)])
        shell="""_render() {
    cat <<-'END'
\tFirst line
\t{{ROLE}}
\tEND
    printf '%s' "$prompt"
}
source ./helpers.sh
PROMPT='Several
lines of text'
"""
        block=list(literals("bin/step",shell))
        self.assertTrue(any(m[:3]==(2,5,"heredoc") and m[3]=="_render/END" and "{{ROLE}}" in m[4]
                            for m in block))
        self.assertTrue(any(m[2]=="include" and "helpers.sh" in m[4] for m in block))
        self.assertTrue(any(m[2:4]==("assignment","PROMPT") and "lines of text" in m[4] for m in block))
        self.assertIn((1,2,"template","prompt.md","a\nb"),
                      list(literals("thinkers/monolith/prompt.md","a\nb")))

    def test_T01_reference_material_is_not_proof_of_activation(self):
        for area in ("tests","audit","experiments","evidence","migration","docs"):
            self.assertEqual(role(EXT+area+"/prompt.md"),"reference")
        self.assertEqual(role("identities/starter-persona.md"),"native")
        self.assertEqual(role("web/server.py"),"adjacent")
        self.assertEqual(role(EXT+"thinkers/continuous/prompt.md"),"extension")
        self.assertEqual(role("thinkers/responder/step"),"native")
