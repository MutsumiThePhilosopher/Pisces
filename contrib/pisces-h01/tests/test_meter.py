"""Counter regressions without the optional offline calibration packages."""
import unittest

from pisces_h01 import meter
from pisces_h01.codec import canonical, Rejected


class Counter(unittest.TestCase):
    def test_reference_samples_and_whitespace(self):
        # Ordinary text, no special token recognition.
        panels=[
            ("追加记录时，与早先版本相反的两个证据仍可追溯。两份记录的日期不同。\n",26,20),
            ("Read the proof before filing it. She's described the page, but where's the erratum?\r\n",19,23),
            (" "*20000,157,157),("好好"*10000,20000,10000),("🙂"*20000,20000,40000),
            (" "*3_600_000,28125,28125)
        ]
        for text,terra,flash in panels:
            for name,expected in (("codex",terra),("deepseek",flash)):
                with self.subTest(provider=name,length=len(text)):
                    self.assertEqual(meter.count(text,name),expected)
        # Unbroken BPE beyond the bounded-heap threshold. See calibration.json.
        self.assertLessEqual(abs(meter.count("aA"*10000,"deepseek")-10001),1)

    def test_escaped_json_counted_at_the_correct_layer(self):
        body='多行🌒\n"\\\\"'*501
        measure=meter.Meter("deepseek")
        tools=[dict(name="record",description=body)]
        calls=[dict(name="record",arguments=canonical(dict(text=body)))]
        messages=[dict(role="assistant",content="",tool_calls=calls,reasoning_content="sample"),
                  dict(role="tool",content=body,tool_call_id="result_1")]
        actual,parts=measure.flash(dict(messages=messages,tools=tools))
        self.assertEqual(actual,sum(meter.count(s,"deepseek") for s in
              ("sample",canonical(calls),canonical(tools),"result_1",body)))
        self.assertEqual(parts,2)
        self.assertNotIn(body,repr(measure.entries))
        self.assertEqual(actual,measure.flash(dict(messages=messages,tools=tools))[0])

    def test_capacity_includes_protocol_and_limits(self):
        for name in ("codex","deepseek"):
            row=meter.allowance(524288,name,15000,250000,258,verified=262144)
            self.assertFalse(row["fits"])
            self.assertEqual(row["effective_tokens"],262144)
            self.assertEqual(row["safe_total_tokens"],
                             250000+15000+5000+row["framing_tokens"])
            self.assertGreater(row["framing_tokens"],258)
            self.assertTrue(meter.allowance(524288,name,15000,250000,258)["fits"])
            with self.assertRaises(Rejected):
                meter.allowance(524288,name,15000,250000,258,verified=-1)
            with self.assertRaises(Rejected):
                meter.allowance(524288,name,-100,250000,258)
            with self.assertRaises(Rejected):
                meter.allowance(512000,name,15000,250000,258)
