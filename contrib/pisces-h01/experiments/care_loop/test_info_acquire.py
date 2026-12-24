import unittest
from dataclasses import replace
from . import test_inquiry
from .info_acquire import InfoSource, acquisition_offers,consume_info
from .intervention import Fixture,GoalCheck
from .pilot import pulse

class InfoAcquire(unittest.TestCase):
    def test_authorized_read_avoids_message(self):
        b=test_inquiry.InquiryTests();b.setUp();q=b.inquiry()
        source=InfoSource("b",b.scope,"publicinfo","source")
        auth=replace(b.auth,operations=b.auth.operations|{"check_info"},refs=b.auth.refs|{"source"})
        offers=acquisition_offers(q,(source,),auth,now=5)
        self.assertEqual(offers[0].operation,"check_info")
        env=Fixture(b.scope,{"publicinfo":"v1"},{"g0":GoalCheck("check_info","publicinfo","v1")})
        # Include the admitted capability reference as support; the read is
        # bound to actual source permission as well as concern evidence.
        opp=replace(q.opportunity,refs=(*q.opportunity.refs,"source"))
        _,result=pulse(opp,offers,b.concerns,b.actions,auth,env,now=5)
        self.assertEqual(result.state,"succeeded")
        self.assertFalse(env.messages)
        answer=consume_info(q,offers[0],result,env,subject="p",scope=b.scope,at=6,
                            allowed_action_ids={result.action_id})
        self.assertEqual((answer.key,answer.value),("b","v1"))
    def test_unknown_or_unpermitted_read_asks_or_abstains(self):
        b=test_inquiry.InquiryTests();b.setUp();q=b.inquiry()
        s=InfoSource("b",b.scope,"privateinfo","unadmitted")
        auth=replace(b.auth,operations=b.auth.operations|{"check_info"})
        self.assertEqual(acquisition_offers(q,(s,),auth,now=5)[0].operation,"ask_user")
        self.assertEqual(acquisition_offers(q,(s,),replace(auth,quiet_until=10),now=5),())
    def test_source_scope_not_crossed(self):
        b=test_inquiry.InquiryTests();b.setUp();q=b.inquiry()
        s=InfoSource("b","other","publicinfo","source")
        auth=replace(b.auth,operations=frozenset({"check_info"}),refs=b.auth.refs|{"source"})
        self.assertEqual(acquisition_offers(q,(s,),auth,now=5),())
