"""Pure projection for existing workspace admission, never an attention selector."""
from __future__ import annotations
import json

def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")

def candidates(observation, limit=16):
    """One latest event per window; background text is not inserted into model prompt.
    Caller must use native attention competition and authorization.
    """
    by_window={}
    for event in observation["events"]:
        if event["kind"] in ("screen","open","close","focus","open_error"):
            by_window[event.get("window", event.get("app"))] = event
    return [{"source":"terminal", "generation":observation["generation"],
             "sequence":e["seq"],"window":e.get("window"),"event":e["kind"],
             "revision":e.get("revision"),"changed_rows":len(e.get("changed_rows", [])),
             "exited":e.get("exited"),"error":e.get("error")}
            for e in sorted(by_window.values(),key=lambda e:e["seq"])[-limit:]]

def view(observation, budget=4096):
    """Bounded text viewport with explicit omission. Untrusted app text is data."""
    if not 1024 <= budget <= 65536:
        raise ValueError("budget")
    screen=observation["screen"]
    result={"schema":"pisces.text-desktop.view/1","untrusted_application_text":True,
            "generation":observation["generation"],"sequence":observation["sequence"],
            "focus":observation["focus"],"focus_epoch":observation["focus_epoch"],
            "gap":observation["gap"],"screen":None,
            "applications":[],"windows":[],"applications_omitted":len(observation.get("applications",[])),
            "windows_omitted":len(observation.get("windows",[]))}
    # A bounded visible launcher/window inventory is required to let the
    # agent choose an application, not just type into the current pane.
    for field in ("windows","applications"):
        for item in observation.get(field,[]):
            result[field].append(item)
            result[field+"_omitted"]-=1
            if len(encode(result))>budget//3:
                result[field].pop()
                result[field+"_omitted"]+=1
    if not screen:
        return result
    rows=screen["rows"]
    data={"window":screen["window"],"app":screen["app"],"revision":screen["revision"],
          "cursor":screen["cursor"],"exited":screen["exited"],"error":screen["error"],
          "height":len(rows),"rows":[],"omitted":len(rows)}
    result["screen"]=data
    if len(encode(result))>budget:
        raise ValueError("metadata_exceeds_budget")
    nearest=sorted(range(len(rows)),key=lambda i:(abs(i-screen["cursor"]["row"]),i))
    for i in nearest:
        pair=[i,rows[i]]
        data["rows"].append(pair)
        data["omitted"]-=1
        if len(encode(result))>budget:
            data["rows"].pop()
            data["omitted"]+=1
    data["rows"].sort()
    return result
