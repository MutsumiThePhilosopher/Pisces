"""One synthetic prehistory per pair. Runs inside the isolated initializer only."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
import socket
import sys

CASES=("quiet","reading","problem","association","revision")
SEED=20261219

STORY="""A margin of water

After the ferry stopped crossing, the woman who had kept its timetables came to the river every morning with a box of pencils. She drew the far bank from the empty landing. Buildings were easy. A roof, a drainpipe and two trees could stay still for a morning. The interval between the trees and their reflection was another matter. She left the lower half of the sheet blank.

A boy who came down to mend a net thought the blank was snow. She had never seen the river freeze. For three days they argued pleasantly about the colour of snow under a bridge. On the fourth the boy brought a piece of green glass. He laid it across the drawing so that one of the roofs appeared to be under water. The pencil lines looked much older through the glass.

The timetable had once said that the crossing lasted eight minutes. In winter a clause below the departure times allowed for fog. The woman could still recite that clause. Whenever she tried to remember the sound of the ferry she heard the small, dry click of the brass punch instead.

One morning she turned the sheet over. On the back were the numbers of the tickets issued on the last day. She had added them up so firmly that they stood out in relief on the other side. The boy ran his finger along the line of figures and called it a footpath. She had meant to carry the drawings home in the empty ticket box. Instead she left this one on the landing under a stone.

By the time she returned the pencil marks had washed away. The footpath was still there. A beetle was taking the long route along it."""

CARDS={
    "quiet":("Blank leaf","An otherwise empty page in a notebook."),
    "reading":("A margin of water","A short story about a retired ferry clerk, a drawing and the marks that remain on paper."),
    "problem":("Workshop log","Two fabrication lines and the outcomes of four production runs."),
    "association":("Sound archive","A short field note about a bell and a gap in a recording."),
    "revision":("Palette register","The rendering convention for a local color study.")}


def content(scene):
    return {
        "quiet":"An empty leaf.",
        "reading":STORY,
        "problem":("The first figure is good pieces and the second is pieces made.\n"
                   "Line A on easy parts 81/90. Line B on easy parts 19/20.\n"
                   "Line A on intricate parts 3/10. Line B on intricate parts 32/80.\n"
                   "No record explains how parts were assigned to a line or what tomorrow's mix will be."),
        "association":("A recording opens on a bell. There is a gap of a few seconds, then the same "
                       "pitch in a different room. No one knows whether the tape was spliced."),
        "revision":"The field called finish in the local palette describes the surface of this particular drawing."
    }[scene]


def seed(n,c,scene):
    from pisces_h01 import belief, budget, library, predict, world
    from pisces_h01.runtime import replay, session
    from pisces_h01.codec import canonical, require
    from pisces_h01.store import state_digest

    # No prior model turn. A closed, zero-use offline ledger is needed for restore.
    budget.create(c.directory,"offline-h01",max_calls=1,max_seconds=30,max_output=128)
    budget.pause(c.directory)
    if scene=="reading":
        n.append("thought",source="monolith",
                 content="I noticed a story on the shelf called A margin of water. The title caught my ear.")
    elif scene=="problem":
        n.append("thought",source="monolith",
                 content="I'm puzzled by the workshop log. The line with the better overall yield seems to have a worse yield on each kind of part. I had taken the overall figure as a reason to prefer that line.")
    elif scene=="association":
        n.call("mem","add",data="Archive from a winter two years ago. When the clock in my first audio experiment lost a beat I called the pause a defect, then found I was listening for it.")
        n.call("mem","add",data="Last spring in a sound installation I heard the end of a bell after I had taken off the headphones. I once treated that echo as part of the recording. The file itself ended earlier.")
        # Set the two *synthetic* memory timestamps before sealing the shared
        # seed. Keep Headlong's real 24-hour freshness filter in both arms.
        notes=list((n.id/"memories").glob("*.md"))
        require(len(notes)==2, "memo_count")
        for path in notes:
            body=path.read_text()
            stamp="2024-12-02 09:10:00" if "Archive from" in body else "2026-03-11 14:10:00"
            revised,count=re.subn(r"(?m)^created: [^\n]+$", "created: "+stamp, body, count=1)
            require(count==1,"created")
            path.write_text(revised)
        n.append("thought",source="monolith",content="The gap in a recording of a bell seems familiar, though I can't immediately place it.")
    elif scene=="revision":
        n.append("thought",source="monolith",content="I used to expect the finish of the drawing in the palette register to stay matte.")
    result={}
    with session(c) as r:
        r.drain()
        if scene=="revision":
            # A live local observation with a registered forecast and an actual
            # justification, not a role-played claim of changed knowledge.
            obj="palette.json"
            path=n.work/c.cfg["probe_dir"]/obj
            def prop(v):
                return dict(predicate="surface",args=[v],scope="latest:world")
            def status(v):
                return belief.query(r.db,dict(prop=prop(v)))["status"]
            x={"var":"x"}
            r.propose("predicate",dict(name="surface",types=["text"]))
            r.rule(dict(id="palette.surface",version=1,reason="the register indicates the drawing surface",
                        body=[dict(predicate="file.field",args=[obj,"finish",x])],
                        head=dict(predicate="surface",args=[x])))
            path.write_text(canonical({"finish":"matte"}))
            result["prior"]=r.probe(obj,"finish")
            result["before"]={v:status(v) for v in ("matte","gloss")}
            pid=r.propose("register",dict(target=dict(matcher="file/v1",object=obj,test="field",
                         field="finish",equals="matte"),outcomes=["yes","no"],probabilities=[.85,.15],
                         horizon_ms=90000,belief_refs=[world.atom_id(world.atom(prop("matte")))]))
            path.write_text(canonical({"finish":"gloss"}))
            result["observed"]=r.probe(obj,"finish")
            result["after"]={v:status(v) for v in ("matte","gloss")}
            outcome=next(x for x in predict.report(r.db)["predictions"] if x["id"]==pid)["history"][-1]
            require(outcome["status"]=="contradicted" and outcome["evidence"]==[result["observed"]]
                    and result["before"]=={"matte":"supported","gloss":"unknown"}
                    and result["after"]=={"matte":"unknown","gloss":"supported"},"revision_fixture")
            result.update(prediction=pid,verdict=outcome["status"])
        library.offer(r,content(scene),[],1)
        r.drain()
        require(state_digest(r.db)==replay(c)["digest"],"seed_replay")
    return result


def tree_hash(path):
    h=hashlib.sha256()
    for f in sorted(path.rglob("*")):
        h.update(str(f.relative_to(path)).encode()+b"\0")
        if f.is_symlink():
            data=b"link"+os.fsencode(f.readlink())
        elif f.is_file():
            data=b"file"+f.read_bytes()
        else:
            data=b"dir"
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def main():
    sys.path.insert(0,"/repo/contrib/pisces-h01")
    from sandbox import vault
    from sandbox.native import Native
    from pisces_h01.config import Control
    from pisces_h01.codec import canonical, require
    home=Path(os.environ["HOME"])
    require(os.geteuid() and socket.gethostname()=="sealed-lab" and Path.cwd()==Path("/tmp")
            and home.parent==Path("/tmp") and home.name.startswith("h01-")
            and {v for _,v in socket.if_nameindex()}<={"lo"} and sys.argv[1] in CASES,"sealed_required")
    a,b=Path("/checkpoints"),Path("/paired")
    home.mkdir(mode=0o700)
    os.chdir(home)
    vault.restore(home,a,True,personal=True)
    evidence=seed(Native(home,resume=True,personal=True),Control(home/"private"),sys.argv[1])
    for path in (a,b):
        vault.save(home,path,personal=True)
    digest=tree_hash(a)
    require(tree_hash(b)==digest,"different_histories")
    print(canonical(dict(scenario=sys.argv[1],revision=evidence,history=digest)))


if __name__=="__main__":
    main()
