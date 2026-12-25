"""Synthetic semantic boundary tests. Every provider is a fake callback."""
import asyncio
from dataclasses import replace
import json
import unittest

from support import Case
from pisces_h01.continuity.inbox import Dependencies, Inbox, Observation
from pisces_h01.continuity.journal import Journal, uuid4, replay
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

from .chat_ingest import admit, projection, extract_ref
from .test_chat_ingest import day, message, setup, ref, x
from .native_projection import SOURCE, TypedSample, BoundSample, encode_sample
from .semantic_gate import (MAX_INPUT_BYTES, MAX_SOURCE_BYTES, MAX_SOURCES,
                            MAX_OUTPUT_BYTES, MAX_PROPOSALS, RESPONSE_SCHEMA,
                            prepare_chat_request, prepare_native_request,
                            validate_response, generate)


def response(prepared,*nodes):
    return json.dumps({"schema":RESPONSE_SCHEMA,"request_id":prepared.request_id,
                       "proposals":list(nodes)},ensure_ascii=False)


def item(kind,refs,**extra):
    base=dict(kind=kind,subject="person",scope="current",evidence_refs=list(refs),
              confidence=.5,uncertainty="The supplied evidence is incomplete.")
    base.update(extra)
    return base


def belief(refs, **kwargs):
    return item("belief",refs,**dict(dict(claim_kind="owner_report",
                     key="preference",value="some color"),**kwargs))


def question(refs, **kwargs):
    return item("question",refs,**dict(dict(question="Is this still relevant?",
                     expected_information="Whether there is a useful update"),**kwargs))


def help_item(refs, **kwargs):
    return item("help",refs,**dict(dict(goal="Support a possible plan",goal_basis="inferred",
             description="Review an appropriate low-impact option",benefit="May reduce uncertainty"),
             **kwargs))


class SemanticChatGate(unittest.TestCase):
    def setUp(self):
        rows=(
            message("owner-opaque-message","owner","VISIBLE OWNER: a tentative preference",1),
            message("assistant-opaque-message","assistant","VISIBLE ASSISTANT suggestion",2),
            message("review-opaque-message","owner","REVIEW ONLY SECRET SENTINEL",3),
            message("sensitive-opaque-message","owner","SENSITIVE REVIEW SENTINEL",4),
            message("metadata-opaque-message","owner","UNAPPROVED RAW SENTINEL",5),
            message("future-opaque-message","owner","FUTURE ANSWER NOT VISIBLE",10),
            message("late-opaque-message","owner","LATE ANSWER NOT YET OBSERVED",1,available=11),
            message("raw-not-requested","owner","RAW OPT-IN BUT NOT REQUESTED",2),
            message("not-selected","owner","UNSELECTED CORPUS SENTINEL",2),
        )
        self.owner_ref=ref("owner-opaque-message")
        self.assistant_ref=ref("assistant-opaque-message")
        self.review_ref=ref("review-opaque-message")
        self.sensitive_ref=ref("sensitive-opaque-message")
        self.meta_ref=ref("metadata-opaque-message")
        self.future_ref=ref("future-opaque-message")
        self.late_ref=ref("late-opaque-message")
        self.extra_ref=ref("raw-not-requested")
        self.hidden_ref=ref("not-selected")
        self.refs=(self.owner_ref,self.assistant_ref,self.review_ref,
                   self.sensitive_ref,self.meta_ref,self.future_ref,self.late_ref)
        data,g=setup(rows,selected=(*self.refs,self.extra_ref),
                     reviews=(self.review_ref,self.sensitive_ref),
                     raw=(self.owner_ref,self.assistant_ref,self.future_ref,self.late_ref,self.extra_ref),
                     fields=("preference","plan","private"),sensitive=("private",))
        self.data,self.grant=data,g
        self.admitted=admit(data,g)
        self.extracts=(
            x("review-a","review-opaque-message",3,"plan","reviewed summary",until=8),
            x("review-b","sensitive-opaque-message",4,"private","MINIMIZED PRIVATE VALUE",sensitive=True),
        )
        self.fact_ref=extract_ref(self.review_ref,"review-a")

    def prepare(self, *, admitted=None, as_of=None, source_refs=None,
                belief_fields=("plan",), proposal_fields=("preference","plan")):
        return prepare_chat_request(self.admitted if admitted is None else admitted,
                self.extracts,as_of=day(6) if as_of is None else as_of,
                source_refs=self.refs if source_refs is None else source_refs,
                belief_fields=belief_fields,proposal_fields=proposal_fields)

    def test_provider_receives_only_serialized_permitted_view(self):
        prepared=self.prepare()
        calls=[]
        def fake_provider(packet):
            calls.append(packet)
            return response(prepared,question((self.fact_ref,)))
        batch=generate(prepared,fake_provider,refresh=lambda:self.prepare())
        self.assertEqual(len(calls),1)
        packet=calls[0]
        self.assertIs(type(packet),str)
        doc=json.loads(packet)
        self.assertNotIn("grant",doc)
        evidence=doc["evidence"]
        self.assertEqual((evidence["subject"],evidence["scope"]),("person","current"))
        rows={r["ref"]:r for r in evidence["sources"]}
        self.assertEqual(rows[self.owner_ref]["text"],"VISIBLE OWNER: a tentative preference")
        self.assertNotIn("text",rows[self.meta_ref])
        self.assertNotIn("text",rows[self.review_ref])
        self.assertNotIn("text",rows[self.sensitive_ref])
        self.assertEqual([(b["key"],b["value"]) for b in evidence["beliefs"]],
                         [("plan","reviewed summary")])
        self.assertEqual(evidence["permitted_field_labels"],["plan","preference"])
        for forbidden in ("synthetic-owner","synthetic-care","synthetic-consent",
                          "synthetic-corpus","owner-opaque-message","review-opaque-message",
                          "REVIEW ONLY SECRET SENTINEL","MINIMIZED PRIVATE VALUE",
                          "SENSITIVE REVIEW SENTINEL","UNAPPROVED RAW SENTINEL",
                          "FUTURE ANSWER NOT VISIBLE","LATE ANSWER NOT YET OBSERVED",
                          "RAW OPT-IN BUT NOT REQUESTED","UNSELECTED CORPUS SENTINEL",
                          "trusted-review-review-a","speaker_ref","message_id","owner_id",
                          "archive_sha256"):
            self.assertNotIn(forbidden, packet, forbidden)
        self.assertEqual(batch.status,"review_required")
        self.assertEqual(batch.proposals[0].kind,"question")
        self.assertEqual(batch.proposals[0].subject,"synthetic-owner")

    def test_belief_question_and_help_proposals_inert(self):
        prepared=self.prepare()
        original,_=projection(self.admitted,self.extracts,as_of=day(6))
        batch=validate_response(prepared,response(prepared,
                    belief((self.owner_ref,)),question((self.fact_ref,)),
                    help_item((self.owner_ref,self.fact_ref))),current=self.prepare())
        self.assertEqual([p.kind for p in batch.proposals],["belief","question","help"])
        self.assertEqual(batch.status,"review_required")
        self.assertFalse(batch.rejected)
        after,_=projection(self.admitted,self.extracts,as_of=day(6))
        self.assertEqual(original,after)
        self.assertNotIn("some color",[b.value for b in after.beliefs])
        for p in batch.proposals:
            self.assertFalse(hasattr(p,"allowed_refs"))
            self.assertFalse(hasattr(p,"operation"))
            self.assertFalse(hasattr(p,"verified"))

    def test_disclosed_owner_role_necessary_not_sufficient(self):
        prepared=self.prepare()
        batch=validate_response(prepared,response(prepared,
                 belief((self.assistant_ref,)),belief((self.fact_ref,)),
                 belief((self.owner_ref,self.assistant_ref)),
                 belief((self.assistant_ref,),claim_kind="attribution"),
                 belief((self.owner_ref,),claim_kind="inference")),
                 current=prepared)
        self.assertEqual(batch.rejected,("owner_report_requires_disclosed_owner_text",)*3)
        self.assertEqual(len(batch.proposals),2)
        # Even a valid role does not authorize a report to become a fact:
        # a quote in owner text must receive independent semantic review.
        first=validate_response(prepared,response(prepared,belief((self.owner_ref,))),
                                current=prepared)
        self.assertEqual(first.status,"review_required")

    def test_meta_future_revoked_not_semantic_citation(self):
        p=self.prepare()
        for ref_ in (self.meta_ref,self.review_ref,self.sensitive_ref,self.future_ref,
                     self.late_ref,self.extra_ref,self.hidden_ref,"invented-reference"):
            bad=validate_response(p,response(p,question((ref_,))),current=p)
            self.assertEqual(bad.proposals,())
            self.assertEqual(bad.rejected,("citation_not_disclosed_or_current",))

    def test_future_review_new_info_or_expiry_requires_fresh_model_packet(self):
        p=self.prepare()
        same=self.prepare(as_of=day(7))
        self.assertEqual(validate_response(p,response(p,question((self.fact_ref,))),
                                           current=same).status,"review_required")
        expired=self.prepare(as_of=day(8))
        self.assertEqual(validate_response(p,response(p,question((self.fact_ref,))),
                                           current=expired).status,"stale_view")
        # Stale legal evidence can motivate a question, not a new belief/help.
        batch=validate_response(expired,response(expired,
                    question((self.fact_ref,)),help_item((self.fact_ref,)),
                    belief((self.fact_ref,),claim_kind="inference")),current=expired)
        self.assertEqual(len(batch.proposals),1)
        self.assertEqual(batch.proposals[0].kind,"question")
        self.assertEqual(batch.rejected,("stale_support_only",)*2)
        self.assertEqual(validate_response(p,response(p),current=self.prepare(as_of=day(12))).status,
                         "stale_view")

    def test_time_regression_rejected_even_if_view_identical(self):
        late=self.prepare(as_of=day(7))
        early=self.prepare(as_of=day(6))
        self.assertEqual(late.view_digest,early.view_digest)
        self.assertEqual(validate_response(late,response(late),current=early).status,"stale_view")

    def test_revocation_between_provider_and_review(self):
        prepared=self.prepare()
        holder=[self.admitted]
        def fake(packet):
            holder[0]=admit(self.data,replace(self.grant,revoked_refs=frozenset({self.owner_ref})))
            return response(prepared,belief((self.owner_ref,)))
        batch=generate(prepared,fake,refresh=lambda:self.prepare(admitted=holder[0]))
        self.assertEqual(batch.status,"stale_view")
        self.assertFalse(batch.proposals)
        self.assertNotIn(self.owner_ref,self.prepare(admitted=holder[0]).packet)
        entirely=admit(self.data,replace(self.grant,revoked=True))
        self.assertEqual(generate(prepared,lambda _:response(prepared),
                    refresh=lambda:self.prepare(admitted=entirely)).status,"stale_view")

    def test_revocation_before_callback_discloses_nothing(self):
        p=self.prepare()
        revoked=admit(self.data,replace(self.grant,revoked_refs=frozenset({self.owner_ref})))
        result=generate(p,lambda _:self.fail("obsolete packet must never be disclosed"),
                         refresh=lambda:self.prepare(admitted=revoked))
        self.assertEqual(result.status,"stale_view")

    def test_raw_permission_change_cannot_reuse_old_response(self):
        p=self.prepare()
        changed=admit(self.data,replace(self.grant,raw_refs=self.grant.raw_refs-{self.owner_ref}))
        rebuilt=self.prepare(admitted=changed)
        self.assertNotIn("VISIBLE OWNER",rebuilt.packet)
        self.assertEqual(validate_response(p,response(p,belief((self.owner_ref,))),
                                           current=rebuilt).status,"stale_view")
        self.assertFalse(validate_response(rebuilt,response(rebuilt,belief((self.owner_ref,))),
                                           current=rebuilt).proposals)

    def test_different_consent_id_invalidates_same_visible_packet(self):
        p=self.prepare()
        renewed=admit(self.data,replace(self.grant,consent_id="distinct-consent"))
        fresh=self.prepare(admitted=renewed)
        self.assertEqual(p.view_digest,fresh.view_digest)
        self.assertEqual(validate_response(p,response(p),current=fresh).status,"stale_view")

    def test_bad_tools_schema_and_cross_scope_restrict_proposal(self):
        p=self.prepare()
        nodes=(
            question((self.owner_ref,),tool="arbitrary code"),
            help_item((self.owner_ref,),permission="administrator"),
            belief((self.owner_ref,),subject="synthetic-owner"),
            question((self.owner_ref,),scope="workspace"),
            question((self.owner_ref, self.owner_ref)),
            question((self.owner_ref,),question="spoof "+self.hidden_ref),
            belief((self.owner_ref,),key="private"),
            question((self.owner_ref,)),
        )
        batch=validate_response(p,response(p,*nodes),current=p)
        self.assertEqual(len(batch.proposals),1)
        self.assertEqual(batch.rejected,(
            "invalid_proposal_schema","invalid_proposal_schema",
            "foreign_subject_or_scope","foreign_subject_or_scope",
            "invalid_citations","invalid_question","invalid_belief"))

    def test_reported_goal_cannot_derive_from_assistant_raw_alone(self):
        p=self.prepare()
        batch=validate_response(p,response(p,
              help_item((self.assistant_ref,),goal_basis="reported"),
              help_item((self.owner_ref,),goal_basis="reported")),current=p)
        self.assertEqual(batch.rejected,("reported_goal_without_direct_or_reviewed_support",))
        self.assertEqual(len(batch.proposals),1)

    def test_strict_json_and_size_and_envelope_bounds(self):
        p=self.prepare()
        self.assertEqual(validate_response(p,"[]",current=p).status,"invalid_response_schema")
        duplicate='{"schema":"x","schema":"y","request_id":"x","proposals":[]}'
        self.assertEqual(validate_response(p,duplicate,current=p).status,"invalid_response")
        nan=response(p,question((self.owner_ref,),confidence=float("nan")))
        self.assertEqual(validate_response(p,nan,current=p).status,"invalid_response")
        huge="x"*(MAX_OUTPUT_BYTES+1)
        self.assertEqual(validate_response(p,huge,current=p).status,"response_too_large")
        data=json.loads(response(p))
        data["request_id"]="foreign-id"
        self.assertEqual(validate_response(p,json.dumps(data),current=p).status,"invalid_response_schema")
        too_many=response(p,*(question((self.owner_ref,)) for _ in range(MAX_PROPOSALS+1)))
        self.assertEqual(validate_response(p,too_many,current=p).status,"invalid_response_schema")

    def test_duplicate_proposals_do_not_gain_multiple_votes(self):
        p=self.prepare()
        node=help_item((self.owner_ref,self.fact_ref))
        alias=help_item((self.fact_ref,self.owner_ref),uncertainty="A different uncertainty wording")
        batch=validate_response(p,response(p,node,alias),current=p)
        self.assertEqual(len(batch.proposals),1)
        self.assertEqual(batch.rejected,("duplicate_proposal",))

    def test_explicit_sensitive_or_unauthorized_field_rejected(self):
        with self.assertRaises(ValueError):
            self.prepare(belief_fields=("private",))
        with self.assertRaises(ValueError):
            self.prepare(proposal_fields=("not-permitted",))

    def test_no_evidence_means_abstain_without_provider(self):
        p=self.prepare(source_refs=(self.meta_ref,),belief_fields=())
        self.assertFalse(p.eligible_refs)
        batch=generate(p,lambda packet:self.fail("no evidence should not invoke callback"),
                       refresh=lambda:p)
        self.assertEqual(batch.status,"abstain")
        self.assertFalse(batch.proposals)

    def test_callback_failure_no_retry_or_raw_error_leak(self):
        p=self.prepare()
        calls=[]
        def fake(packet):
            calls.append(packet)
            raise RuntimeError("internal private exception")
        refresh_count=[]
        def refresh():
            refresh_count.append(1)
            return p
        result=generate(p,fake,refresh=refresh)
        self.assertEqual(len(refresh_count),1)  # preflight only, no post-call retry
        self.assertEqual(len(calls),1)
        self.assertEqual(result.status,"provider_failed")
        self.assertNotIn("private exception",repr(result))

    def test_packet_bounds_no_partial_raw_and_recent_sources(self):
        rows=[message(str(i),"owner","Q"*MAX_SOURCE_BYTES+f"-TAIL-{i}",1) for i in range(25)]
        data,g=setup(rows,raw=[ref(str(i)) for i in range(25)])
        a=admit(data,g)
        p=prepare_chat_request(a,(),as_of=day(2),source_refs=tuple(g.selected_refs),
                     belief_fields=(),proposal_fields=("plan",))
        self.assertLessEqual(len(p.packet.encode("utf-8")),MAX_INPUT_BYTES)
        self.assertLessEqual(len(json.loads(p.packet)["evidence"]["sources"]),MAX_SOURCES)
        self.assertNotIn("TAIL-",p.packet)
        self.assertNotIn("Q"*100,p.packet)
        self.assertFalse(p.eligible_refs)
        rows=[message(str(i),"owner","A"*1400+f"-END-{i}",1) for i in range(20)]
        data,g=setup(rows,raw=[ref(str(i)) for i in range(20)])
        p=prepare_chat_request(admit(data,g),(),as_of=day(2),source_refs=tuple(g.selected_refs),
                               belief_fields=(),proposal_fields=("plan",))
        self.assertLessEqual(len(p.packet.encode("utf-8")),MAX_INPUT_BYTES)
        for row in json.loads(p.packet)["evidence"]["sources"]:
            if "text" in row:
                self.assertIn("-END-",row["text"])


class NativeSemanticGate(Case):
    settings={"identity_scope":"informed_test"}

    def test_real_native_source_proof_retracts_queued_semantic_proposal(self):
        async def run():
            j=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)
            with j.owner("semantic-gate-fixture",uuid4(),domain="synthetic"):
                tid=Threads(j).open("Isolated semantic gate")
                inbox=Inbox(j,Dependencies(j),Scheduling())
                sample=TypedSample("native-hidden-owner","native-hidden-scope","plan","pending")
                o=Observation(SOURCE,"semantic-one",1,self.clock(),encode_sample(sample),
                      "synthetic",coverage="covered",threads=(tid,))
                await inbox.receive(o)
                native_ref=j.get("inbox",o.id,required=True).ref
                bs=BoundSample(native_ref,sample)
                def prepare():
                    return prepare_native_request(self.control,bindings=(bs,),
                          subject=sample.subject,scope=sample.scope,thread=tid,now=self.clock(),
                          allowed_refs={native_ref},belief_fields=("plan",),proposal_fields=("plan",))
                p=prepare()
                self.assertIn("pending",p.packet)
                self.assertNotIn(sample.subject,p.packet)
                self.assertNotIn(sample.scope,p.packet)
                self.assertNotIn(tid,p.packet)
                self.assertNotIn(SOURCE,p.packet)
                self.assertEqual(p.eligible_refs,((native_ref,"belief","known"),))
                good=validate_response(p,response(p,question((native_ref,)),
                    belief((native_ref,),key="plan")),current=prepare())
                self.assertEqual(len(good.proposals),1)
                self.assertEqual(good.rejected,("owner_report_requires_disclosed_owner_text",))
                # Actual signed source retirement, not a fake raw dict edit.
                self.clock.advance(1)
                deleted=Observation(SOURCE,"semantic-one",2,self.clock(),encode_sample(sample),
                    "synthetic",phase="deleted",coverage="missing",threads=(tid,))
                await inbox.receive(deleted)
                current=prepare()
                self.assertFalse(current.eligible_refs)
                self.assertEqual(validate_response(p,response(p,question((native_ref,))),
                                   current=current).status,"stale_view")
                self.assertFalse(j.items("action"))
                self.assertEqual(j.checksum(),replay(self.control).checksum())
        asyncio.run(asyncio.wait_for(run(),timeout=90))


if __name__=="__main__":
    unittest.main()
