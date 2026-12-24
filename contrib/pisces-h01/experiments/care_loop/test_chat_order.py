import hashlib,json,unittest
from .chat_ingest import Grant,admit,source_ref
from .chat_order import ordered_view

class ChatOrder(unittest.TestCase):
    def test_equal_time_source_order_and_revocation(self):
        t="2024-01-01T00:00:00Z";future="2024-01-02T00:00:00Z"
        items=[dict(corpus="toy",conversation="c",message_id=i,speaker_id="s",role="owner",
                   sent_at=at,available_at=at,scope="scope",text="fixture content")
               for i,at in (("z",t),("a",t),("k",future))]
        data="".join(json.dumps(r)+"\n" for r in items).encode()
        refs=[source_ref("toy","c",r["message_id"]) for r in items]
        grant=Grant("fixture","toy",hashlib.sha256(data).hexdigest(),"s","scope",
                         frozenset(refs),t,future,reviewed_refs=frozenset(refs),raw_refs=frozenset({refs[0]}),
                         revoked_refs=frozenset({refs[1]}))
        state=admit(data,grant);m,raw=ordered_view(data,state,t)
        self.assertEqual([x.message_id for x in m],["z"])
        self.assertEqual(len(raw),1)
        from dataclasses import replace
        state2=admit(data,replace(grant,revoked_refs=frozenset()))
        m,raw=ordered_view(data,state2,t)
        self.assertEqual([x.message_id for x in m],["z","a"])
        self.assertEqual(len(raw),1)
        with self.assertRaises(ValueError):ordered_view(data+b" ",state2,t)
