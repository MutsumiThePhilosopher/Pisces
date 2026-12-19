"""Optional slow integration test. Simulate a 108-second provider without any real account."""
from pathlib import Path
import json
import runpy
import sys
import tempfile
import time
from unittest.mock import patch

sys.dont_write_bytecode=True
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from pisces_h01 import limits, native_model
from sandbox import vault


def main():
    trial = runpy.run_path(str(BASE/"deploy/chatgpt-session"))
    probe = runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
    turn = trial["turn"]
    simulated = native_model.SIMULATED
    policy = limits.Limits(shared_max_output=10000, shared_timeout=300)
    seen = []

    def delayed(auth, opts, prompt):
        assert auth is None and opts["worker_seconds"] == 300 and prompt["max_output"] == 10000
        assert opts["shared"] and opts["requested_effort"] == "max"
        seen.append(opts["wake_turns"])
        slow = len(seen) == 1
        if slow:
            time.sleep(108)
        retries, reply = turn(auth,opts,prompt)
        if slow:
            reply["usage"] = dict(in_tok=13, out_tok=10000, think_tok=9700)
        return retries, reply

    with tempfile.TemporaryDirectory() as tmp:
        slot=str(Path(tmp)/"slow")
        with vault.locked(slot,simulated,True):
            trial["launch"](None,probe,{},wake=(slot,1,"A page in a clockmaker's journal.",[]))
        report={}
        window=dict(round=1,limit=1,requests_left=7,seconds_left=480,rest_seconds=300)
        with vault.locked(slot,simulated), patch.dict(trial["launch"].__globals__,turn=delayed):
            trial["launch"](None,probe,report,wake=(slot,2,None,[]),before_turn=lambda:None,
                            controls=policy,window=window)
        r = report["result"]
        assert seen == [7,6] and report["ending"] == "voluntary_final" and r["complete"]
        assert r["ledger_matches"] and r["replay_matches"] and not r["sent_external"]
        assert r["usage"]["out_tok"] == 10007 and r["shell_exits"] == [0,0]
        assert report["requests"][0]["rtt_s"] >= 108
        print(json.dumps(dict(simulated=True,mode="offline",calls=r["calls"],usage=r["usage"],
                         rtt=[q["rtt_s"] for q in report["requests"]],
                         worker_seconds=[q["worker_seconds"] for q in report["requests"]],
                         max_output=[q["max_output"] for q in report["requests"]],
                         ledger=r["ledger_matches"],replay=r["replay_matches"],
                         ending=report["ending"],shell_exits=r["shell_exits"],
                         sent_external=r["sent_external"]),sort_keys=True))


if __name__ == "__main__":
    main()
