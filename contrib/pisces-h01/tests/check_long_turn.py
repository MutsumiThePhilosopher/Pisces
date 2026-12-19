"""Optional slow integrations. No account, only a local model protocol fixture."""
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


def main(continuous=False):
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
        if slow and not continuous:
            time.sleep(108)
        if continuous and slow:
            # Real worker handler and SIGALRM under a private model-less test HOME.
            # A 394s live stream crosses the old 300s/375s/380s/390s guards.
            import io
            from types import SimpleNamespace
            from pisces_h01.codec import canonical
            with tempfile.TemporaryDirectory() as tmp:
                env = dict(PATH="/usr/bin:/bin", HOME=tmp, CODEX_HOME=tmp, LANG="C.UTF-8",
                           H01_TEST_STREAM="long")
                offline = dict(client_env=lambda *_:env, CLI=BASE/"tests/offline-codex", status=lambda _:True)
                raw=canonical(dict(pin=simulated,block=prompt,wake_turns=opts["wake_turns"],shared=True,
                         effort="max",timeout=300,deadline=opts["deadline"])).encode()
                output=[]
                with patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(raw))), \
                     patch.dict(probe["provider"].__globals__,emit=output.append):
                    probe["provider"]("native",offline)
                result,=output
                assert result["ok"] and result["progress_events"]==5
                opts["progress"]={k:result[k] for k in ("progress_events","quiet_ms")}
                opts["effort"]=result["effort"]
                retries,reply=result["client_retries"],result["reply"]
        else:
            retries, reply = turn(auth,opts,prompt)
        if slow:
            reply["usage"] = dict(in_tok=13, out_tok=10000, think_tok=9700)
        return retries, reply

    with tempfile.TemporaryDirectory() as tmp:
        slot=str(Path(tmp)/"slow")
        with vault.locked(slot,simulated,True):
            trial["launch"](None,probe,{},wake=(slot,1,"A page in a clockmaker's journal.",[]))
        report={}
        # Both submissions must fit a fresh 300s idle interval + 90s cleanup.
        # This is fake time allowance only. The 480s comparison grant is immutable.
        window=dict(round=1,limit=1,requests_left=7,seconds_left=900 if continuous else 600,rest_seconds=300)
        with vault.locked(slot,simulated), patch.dict(trial["launch"].__globals__,turn=delayed):
            trial["launch"](None,probe,report,wake=(slot,2,None,[]),before_turn=lambda:None,
                            controls=policy,window=window)
        r = report["result"]
        assert seen == [7,6] and report["ending"] == "voluntary_final" and r["complete"]
        assert r["ledger_matches"] and r["replay_matches"] and not r["sent_external"]
        assert r["usage"]["out_tok"] == 10007 and r["shell_exits"] == [0,0]
        assert report["requests"][0]["rtt_s"] >= 108
        if continuous:
            assert report["requests"][0]["rtt_s"] >= 394
        print(json.dumps(dict(simulated=True,mode="offline",calls=r["calls"],usage=r["usage"],
                         rtt=[q["rtt_s"] for q in report["requests"]],
                         progress=[q.get("progress_events") for q in report["requests"]],
                         worker_seconds=[q["worker_seconds"] for q in report["requests"]],
                         max_output=[q["max_output"] for q in report["requests"]],
                         ledger=r["ledger_matches"],replay=r["replay_matches"],
                         ending=report["ending"],shell_exits=r["shell_exits"],
                         sent_external=r["sent_external"]),sort_keys=True))


if __name__ == "__main__":
    assert sys.argv[1:] in ([],["--continuous"])
    main(bool(sys.argv[1:]))
