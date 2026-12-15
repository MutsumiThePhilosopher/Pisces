"""Ordinary desktop input syntax, current sites and explicit single-effect review."""
import json
import unittest

from . import activities as a,desktop_input as layout,desktop_pointer,operations,proposal_format
from .conjecture import canonical


class DesktopInput(unittest.TestCase):
    def setUp(self):
        self.snap = dict(desktop_input=True,tools=operations.allowed("display",True,True),
                         default_refs=["screen"],refs=dict(e1="screen"),
                         aim=dict(source="screen",points=dict(p1=dict(屏幕坐标=[118,241]))))

    def submit(self,**values):
        proposal = a.parse(canonical(values),snapshot=self.snap)
        args,refs = a.dispatchable(proposal,self.snap)
        if "tool" in proposal:
            operations.validate(proposal["tool"],args)
        return proposal.get("tool"),args,refs

    def test_click_type_and_save_one_sequence(self):
        stream = "<click p1>一条笔记<Enter>2 << 3<Ctrl+s><photo>"
        tool,args,refs = self.submit(input=stream)
        self.assertEqual((tool,refs),("keys",["screen"]))
        self.assertEqual(args["events"],[dict(mouse=dict(action="click",x=118,y=241)),
            dict(text="一条笔记"),dict(key="Enter"),dict(text="2 < 3"),dict(key="Ctrl+s")])
        resolved = layout.render(tool,args)
        self.assertEqual(layout.lower(resolved,self.snap)[:2],(tool,args))
        self.assertNotIn("p1",resolved)
        self.assertEqual(self.submit(input="<photo 12 18 130 46>")[:2],("look",dict(box=[12,18,130,46])))
        self.assertEqual(self.submit(input="<photo>")[0],"look")

    def test_review_uses_original_pixels_not_new_point_labels(self):
        tool,args,_ = self.submit(input="<double_click p1>")
        self.snap.update(considers="prior",confirmation=dict(intent="prior",tool=tool,args=args))
        self.snap["aim"]["points"]["p1"]["屏幕坐标"] = [65,324]
        self.assertEqual(self.submit(input="<confirm>")[:2],("mouse",dict(action="double_click",x=118,y=241)))
        self.assertEqual(self.submit(input="<double_click p1>")[1]["x"],65)
        self.snap["considers"] = "other"
        with self.assertRaises(ValueError):
            self.submit(input="<confirm>")
        observed = dict(ref="before",shape=[1440,900],method="native",seal="near")
        layout.check_anchors([observed],[dict(observed,ref="later")])
        with self.assertRaises(ValueError):
            layout.check_anchors([observed],[dict(observed,ref="later",seal="changed")])

    def test_only_explicit_input_operates(self):
        self.assertEqual(self.submit(idea="我想过 <click 118 241>")[0],None)
        self.assertEqual(self.submit()[0],None)
        self.assertEqual(set(self.snap["tools"]),{"mouse","look","keys"})
        for invalid in (dict(tool="look"),dict(input="<click p2>"),dict(input="<Ctrl+Alt+t>"),
                        dict(input="<photo>后续"),dict(input="<click 1 1>",args={})):
            with self.assertRaises(ValueError):
                self.submit(**invalid)
        with self.assertRaises(ValueError):
            a.parse('{"input":"<click 48 32>"}',True,snapshot=self.snap)
        self.assertNotIn("keys",operations.allowed("display",True))
        self.assertNotIn("keys",operations.allowed(None))
        with self.assertRaises(ValueError):
            operations.allowed(None,True,True)

    def test_real_bundle_has_no_application_access_without_permission(self):
        d = dict(__name__="__main__",__package__=None)
        exec(desktop_pointer.bundle(keyboard=True),d)
        spec = dict(id="once",tool="keys",args=dict(events=[dict(text="个人记录")]),anchor=[])
        self.assertEqual(d["handle_desktop"](spec,{})["status"],"failed")
        self.assertNotIn("def key_sequence(",desktop_pointer.bundle())

    def test_schema_only_offers_current_sites(self):
        model = json.loads(proposal_format.build(self.snap))
        fields = [mode["properties"] for mode in model["anyOf"]]
        self.assertFalse(any(k in row for row in fields for k in ("tool","args")))
        feature, = [row["input"] for row in fields if "input" in row]
        self.assertRegex("<click p1>文字<Enter>",feature["pattern"])
        self.assertNotRegex("<click p2>",feature["pattern"])
        self.assertNotRegex("<confirm>",feature["pattern"])

    def test_chat_and_document_end_tokens_can_differ(self):
        from types import SimpleNamespace as NS
        from .decoding import AnswerMask
        tokenizer = NS(eos_token_id=46,pad_token_id=44)
        worker = NS(vision=NS(processor=NS(tokenizer=tokenizer)))
        mask = AnswerMask(worker,8,proposal_format.build(self.snap))
        options = mask.generation()
        self.assertEqual(options["logits_processor"],[mask])
        self.assertEqual(options["eos_token_id"],46)
        self.assertFalse(mask.closed([8,9,44]))
        self.assertFalse(mask.closed([8,9]))
        self.assertTrue(mask.closed([8,9,46]))
