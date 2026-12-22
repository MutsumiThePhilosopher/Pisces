"""Generated native coordinates must not compete with user text in the number scan."""
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from test_workspace import continuity
from pisces_h01.attention import CARD
from pisces_h01.codec import canonical, key, Rejected
from pisces_h01.continuity.workspace import PARTS, optional, sensitive_card

SOURCE = "cdefabcd-1234-4321-8987-eeeeffffeeee"


def item(kind, value):
    p = optional(kind, value, [SOURCE], 1000, .8)
    return dict(kind=kind, refs=p["refs"], target=p["target"], changed=p["changed"], data=value)


class TypedWorkspaceReferences(AsyncCase):
    def test_confirmations_scan_arguments_but_not_native_receipt_ids(self):
        prediction = "cdefabcd-1234-5321-8987-eeeeffffeeee"
        target = dict(matcher="event/v1", topic="result", object="gauge", value="east")
        data = dict(prediction=prediction, target=target, actual="yes",
                    status="verified", reason="observed")
        row = dict(kind="prediction_confirmation", target=prediction, changed=1000,
                   refs=[SOURCE, key("observation")], data=data)
        original = canonical(row)
        self.assertTrue(CARD.search(original))
        self.assertFalse(sensitive_card(row))
        self.assertEqual(canonical(row), original)
        # A caller's argument remains subject to the same check, even for
        # an instance that happens to look like a controller-generated ID.
        for field in ("object", "topic", "value", "instance"):
            with self.subTest(field=field):
                supplied = dict(target, **{field: SOURCE})
                self.assertTrue(sensitive_card(dict(row, data=dict(data, target=supplied))))
        self.assertTrue(sensitive_card(dict(row, data=dict(data, actual=SOURCE))))
        self.assertTrue(sensitive_card(dict(row, extra=SOURCE)))
        for altered in (dict(row, target=key("different")), dict(row, refs=[SOURCE]),
                        dict(row, refs=[SOURCE, "1234-4321-8987"]),
                        dict(row, data=dict(data, status="invalid"))):
            with self.assertRaises(Rejected):
                sensitive_card(altered)

    def test_only_exact_native_coordinates_get_structural_treatment(self):
        for kind in (*PARTS, "library"):
            with self.subTest(kind=kind):
                row = item(kind, dict(text="A quiet reading."))
                original = canonical(row)
                self.assertTrue(CARD.search(original))
                self.assertFalse(sensitive_card(row))
                self.assertEqual(canonical(row), original)
                for text in (SOURCE, "1234-4321-8987"):
                    self.assertTrue(sensitive_card(item(kind, dict(text=text))))
                    self.assertTrue(sensitive_card(dict(row, extra=text)))
                self.assertTrue(sensitive_card(dict(row, target=key("another"))))
                self.assertTrue(sensitive_card(dict(row, refs=[SOURCE, SOURCE])))
                with self.assertRaises(Rejected):
                    sensitive_card(dict(row, refs=["1234-4321-8987"]))

    def test_top_goal_with_digit_groups_in_signed_source_is_actually_presented(self):
        async def scenario(j, thread, gate, provider):
            proof = j.emit("workspace.proposed", facts=dict(changed=0), event=SOURCE)
            self.assertEqual(proof, SOURCE)
            goal = optional("goal", dict(text="Read a different instrument."), [proof], j.clock(), .80)
            other = optional("recap", dict(text="A prior observation."), [j.control.root], j.clock(), .60)
            presented = []

            async def answer(packet, activity, body):
                presented.extend(continuity(body)["broadcast"])
                return "Seen."

            provider.respond = answer
            with patch.object(gate.compiler.workspace, "_collect",
                              return_value=([goal, other], "normal", 1, 1200, [], 0)):
                outcome = await gate.submit(invoke(thread))
            self.assertTrue(outcome.usable)
            self.assertEqual([x["id"] for x in presented], [goal["id"]])
            self.assertEqual(presented[0]["value"]["refs"], [SOURCE])
            self.assertEqual(presented[0]["value"]["data"], goal["_data"])
            self.assertEqual(j.get("cursor", "board").data["selected"], [goal["id"]])

        self.drive(scenario, options=dict(workspace=True))
