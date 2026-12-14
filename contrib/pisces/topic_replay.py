"""Pause one topic, miss a few days, resume while offline and then receive updates."""
import json
import subprocess
import sys
import time

from ledger import SOURCES
from runtime import PROFILE
from test_replay import instance


def replay():
    with instance("topic-control") as run:
        run.start(follow_review=True, autobiography=True)
        now = int(time.time())
        day = 86400
        versions = {}

        def post(actor, topic, kind, signal, at):
            stream = "follow_"+kind
            key = (actor, topic, stream)
            n = versions[key] = versions.get(key, 0)+1
            result = run.ask("event", event=dict(kind=stream, source=SOURCES[stream],
                id=f"{actor}-{topic}-{kind}-{n}", subject=actor, version=n,
                at=at, visible_to=["pisces"], value=dict(topic=topic, signal=signal)))
            if result["status"] != "applied":
                raise ValueError("fixture report not applied")

        def call(*args, rejected=None):
            result = subprocess.run([sys.executable, PROFILE/"runtime.py", "--state", run.state,
                                     "topic", *args], text=True, capture_output=True, timeout=12)
            if rejected and result.returncode == 1 and rejected in result.stderr:
                return "held"
            if result.returncode or rejected:
                raise RuntimeError("unexpected operator result")
            return json.loads(result.stdout)

        def key():
            task = run.ask("follow-up")["task"]
            return task["key"] if task else None

        original = call("cedar", "garden")
        for actor, topic in (("cedar", "garden"), ("cedar", "music"), ("linden", "garden")):
            call(actor, topic, "allow", "--after", "0")
            post(actor, topic, "source", "online", now-6*day)
            for ago in (5, 4, 3):
                post(actor, topic, "arrival", "arrival", now-ago*day)
        before = call("cedar", "garden")
        initial = key()
        paused = call("cedar", "garden", "pause", "--after", "1")
        stale = call("cedar", "garden", "revoke", "--after", "1", rejected="version changed")
        post("cedar", "garden", "arrival", "arrival", now-day+7200)
        post("cedar", "garden", "source", "offline", now-20)
        run.kill()
        run.start(follow_review=True, autobiography=True)
        still = call("cedar", "garden")
        others = sorted([s["key"] for s in run.ask("follow-up")["states"] if s["status"] == "overdue"])
        while_paused = [e for e in run.ask("episodes")["follow_episodes"]
                        if (e["subject"], e["topic"]) == ("cedar", "garden")]
        offline = call("cedar", "garden", "resume", "--after", "2")
        post("cedar", "garden", "source", "online", now)
        online = call("cedar", "garden")
        ended = call("cedar", "garden", "revoke", "--after", "3")
        run.kill()
        status = run.start(follow_review=True, autobiography=True)
        reopen = call("cedar", "garden", "resume", "--after", "4", rejected="invalid topic transition")
        last = call("cedar", "garden")
        rows = [original, before, paused, still, offline, online, ended, last]
        return dict(permissions=[s["permission"] for s in rows], statuses=[s["status"] for s in rows],
                    versions=[s["version"] for s in rows], other_topics=others, initial=initial,
                    stale_edit=stale, blocked_reopen=reopen, paused_live_recall=len(while_paused),
                    history_visible=[i for i, r in enumerate(rows) if "recent_arrivals" in r],
                    current_reports=len(online["recent_arrivals"]), source=online["last_source_report"]["source"],
                    source_status=offline["last_source_report"]["state"],
                    hours_to_next=(online["expected"]-now)/3600,
                    any_outbound=any(r["outbound"] for r in rows), simulated_effects=len(status["effects"]))


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
