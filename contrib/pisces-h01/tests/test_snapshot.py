"""Digital publications and missing pairs. Only the model and labelled input readings are synthetic."""
from pathlib import Path
import json
import os
import tempfile
import unittest

from native import BASE
from pisces_h01 import library, snapshots, web
from pisces_h01.codec import Rejected, canonical, millis
from sandbox import night_review
import public_comparison


def feed(at, temp=9, acquired=None):
    return dict(source="weather",url=web.endpoint("weather"),description=web.DESCRIPTIONS["weather"],
                fetched_ms=at if acquired is None else acquired,samples=[[at,temp,3.8]])


def bulletin(t,title):
    return dict(source="science",url=web.endpoint("science"),description=web.DESCRIPTIONS["science"],
                fetched_ms=t,articles=[dict(published_ms=t-15000,headline=title,summary="Visible only locally")])


def put(folder,n,items):
    record=dict(edition=n,first=n==1,sources=[snapshots.describe(x) for x in items],draft=library.index("draft"))
    (folder/f"{n}.json").write_text(canonical(record))
    for item in items:
        (folder/f'{n}-{item["source"]}.json').write_text(canonical(item))
    return record


class Snapshot(unittest.TestCase):
    def test_T03_T05_T06_T12_distinct_report_and_request_clocks_no_search_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            read=lambda *args:library.library_command("web "+args[0],args[1:],d)
            t=millis()-9000
            one=put(d,1,[feed(t),bulletin(t,"First orbit")])
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            second=put(d,2,[feed(t,acquired=t+100),dict(bulletin(t,"First orbit"),fetched_ms=t+100)])
            self.assertEqual(read("compare","weather")["status"],"same")
            self.assertNotEqual(one["sources"][0]["digest"],second["sources"][0]["digest"])
            self.assertEqual(one["sources"][0]["content_hash"],second["sources"][0]["content_hash"])
            put(d,3,[feed(t,8,t+200),bulletin(t+200,"Second orbit")])
            self.assertEqual(read("compare","weather")["status"],"changed")
            self.assertEqual(read("list")["network"],"offline")
            self.assertEqual(read("compare","science","2")["status"],"same")
            self.assertEqual([x["headline"] for x in read("find","Orbit")["matches"]],["Second orbit","First orbit"])
            self.assertFalse(read("find","$(touch anything)")["matches"])
            self.assertFalse((d/"anything").exists())
            for args in (("compare","../../a"),("find","a","b"),("find","a\nb"),
                         ("read","https://example.invalid"),("list","1"),("compare","weather","99")):
                with self.assertRaises(Rejected):
                    read(*args)
            put(d,4,[])
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            put(d,5,[feed(t,8,t+400)])
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            put(d,6,[feed(t,9,t+400)])
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            put(d,7,[feed(t,5,t+250)])
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            old=put(d,8,[feed(t,5,t+500)])
            old["sources"][0].pop("content_hash")
            (d/"8.json").write_text(canonical(old))
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            self.assertEqual(read("read","weather")["status"],"unverified_public_report")
            put(d,9,[feed(t,5,t+650)])
            self.assertEqual(read("compare","weather")["status"],"unobserved")
            (d/"8-weather.json").write_text("{}")
            with self.assertRaisesRegex(Rejected,"changed_source"):
                read("compare","weather")

    def test_T05_T08_changed_report_does_not_prompt_the_error_followup(self):
        # Different feed, real publication path. The observation's own time
        # can precede both acquisitions, even when its published value changes.
        at=millis()-7200000
        def supplies(index):
            return [dict(source="geomagnetic",url=web.endpoint("geomagnetic"),
                         description=web.DESCRIPTIONS["geomagnetic"],fetched_ms=millis(),
                         samples=[[at,3.0 if index==1 else 3.33,8]])]
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"digital"
            result=public_comparison.run(slot,supplies,telemetry="simulated")
            self.assertEqual([x["choice"] for x in result["responses"]],["forecast","idle","idle"])
            self.assertNotIn("prediction_error",result["responses"][1]["candidates"])
            self.assertEqual(result["independent"]["web_comparisons"],2)
            evidence=result["independent"]
            self.assertEqual((evidence["report_registered"],evidence["report_verified"],
                              evidence["report_contradicted"],evidence["report_mean_brier_micro"]),(1,1,0,10000))
            log,=(slot/"checkpoints/v3/ids/pisces/trajectories").glob("*/trajectory.jsonl")
            rows=[json.loads(line) for line in log.read_bytes().splitlines()]
            readings=[s for s in rows if s.get("kind")=="h01.observation.recorded" and
                      s["payload"]["detail"].get("topic")==snapshots.TOPIC]
            self.assertEqual([s["payload"]["detail"]["value"] for s in readings],["changed","same"])
            self.assertGreater(readings[0]["occurred_at"],at)
            out,=[s["payload"] for s in rows if s.get("kind")=="h01.prediction.resolved"]
            self.assertEqual((out["status"],out["actual"],out["brier"]),("verified","changed",.01))
            self.assertFalse(any("pisces-h01 web compare" in s.get("cmd","") and s["type"]=="reasoning"
                                 for s in rows))
            if os.getenv("H01_EVIDENCE"):
                result["adjudications"]=[out]
                (Path(os.environ["H01_EVIDENCE"])/"digital-match.json").write_text(
                    json.dumps(result,indent=2)+"\n")

    def test_T05_T06_T08_T11_real_web_comparison_command_after_simulated_measurement(self):
        t=millis()-60000
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"signal"
            result=public_comparison.run(slot,lambda _: [feed(t,acquired=millis())],telemetry="simulated")
            self.assertEqual([x["choice"] for x in result["responses"]],
                             ["forecast","compare","forecast_after_comparison","idle"])
            self.assertIn("prediction_error",result["responses"][1]["candidates"])
            self.assertEqual(result["independent"]["web_comparisons"],2)
            log,=(slot/"checkpoints/v3/ids/pisces/trajectories").glob("*/trajectory.jsonl")
            rows=[json.loads(line) for line in log.read_bytes().splitlines()]
            evidence=result["independent"]
            self.assertEqual((evidence["report_registered"],evidence["report_verified"],
                              evidence["report_contradicted"],evidence["report_mean_brier_micro"]),(2,1,1,425000))
            self.assertGreaterEqual(evidence["stdout_wakes"],1)
            offers=[s for s in rows if s.get("kind")=="h01.library.offered"]
            seen=[s for s in rows if s.get("kind")=="h01.observation.recorded" and
                  s["payload"]["detail"].get("topic")==snapshots.TOPIC]
            self.assertEqual(len(seen),2)
            self.assertEqual([s["causal_refs"] for s in seen],[[x["step_id"],y["step_id"]]
                             for x,y in zip(offers,offers[1:])])
            for i,s in enumerate(seen):
                self.assertEqual(s["occurred_at"],offers[i+1]["payload"]["sources"][0]["fetched_ms"])
                self.assertLessEqual(s["occurred_at"],s["observed_at"])
                self.assertEqual(s["payload"]["detail"]["value"],"same")
            self.assertNotEqual(seen[0]["payload"]["detail"]["instance"],seen[1]["payload"]["detail"]["instance"])
            forecasts=[s for s in rows if s.get("kind")=="h01.prediction.registered"]
            outcomes=[s["payload"] for s in rows if s.get("kind")=="h01.prediction.resolved"]
            self.assertEqual([o["status"] for o in outcomes],["contradicted","verified"])
            self.assertEqual([o["brier"] for o in outcomes],[.81,.04])
            for pred,obs,judgment in zip(forecasts,seen,outcomes,strict=True):
                self.assertEqual(pred["step_id"],judgment["prediction"])
                self.assertLess(pred["observed_at"],obs["occurred_at"])
                self.assertEqual(judgment["evidence"],[obs["step_id"]])
            self.assertTrue(any("pisces-h01 web compare" in s.get("cmd","") and s["type"]=="reasoning"
                                for s in rows))
            with self.assertRaises(Rejected):
                night_review.check_comparisons([],offers[0],offers[1])
            with self.assertRaises(Rejected):
                night_review.check_comparisons([dict(seen[0],producer="model")],offers[0],offers[1])
            root=offers[0]["identity_id"]
            review=night_review.report_review.scores
            def edited(old,**items):
                return [dict(row,**items) if row is old else row for row in rows]
            verdict=next(s for s in rows if s.get("kind")=="h01.prediction.resolved")
            self.assertEqual(review(rows,root)["report_mean_brier_micro"],425000)
            pending=review(rows[:rows.index(seen[0])],root)
            self.assertEqual((pending["report_registered"],pending["report_unscored"],
                              pending["report_mean_brier_micro"]),(1,1,None))
            for data in (dict(brier=.01),dict(surprise=.01),dict(previous=seen[1]["step_id"]),
                         dict(evidence=[seen[1]["step_id"]]),dict(actual="changed"),
                         dict(commitment="0"*64),dict(status="verified")):
                with self.subTest(fields=tuple(data)),self.assertRaises(Rejected):
                    review(edited(verdict,payload=dict(verdict["payload"],**data)),root)
            with self.assertRaises(Rejected):
                review(edited(forecasts[0],observed_at=forecasts[0]["payload"]["start"]),root)
            with self.assertRaises(Rejected):
                review(edited(seen[0],occurred_at=forecasts[0]["observed_at"]),root)
            with self.assertRaises(Rejected):
                review(edited(seen[0],mode="simulation"),root)
            with self.assertRaises(Rejected):
                review(edited(verdict,causal_refs=[]),root)
            with self.assertRaises(Rejected):
                review(edited(verdict,producer="model"),root)
            with self.assertRaises(Rejected):
                review(rows+[verdict],root)
            out=os.getenv("H01_EVIDENCE")
            if out:
                result["adjudications"]=outcomes
                def references(messages):
                    return [{k:q[k] for k in ("kind","step_id","producer","mode","payload","causal_refs",
                                             "observed_at","occurred_at")} for q in messages]
                result["observations"]=references(seen)
                result["forecasts"]=references(forecasts)
                result["offers"]=references(offers)
                (Path(out)/"digital-report.json").write_text(json.dumps(result,indent=2)+"\n")
