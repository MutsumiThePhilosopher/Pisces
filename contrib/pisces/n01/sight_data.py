"""Validate file hashes off-policy, then strip all metadata before inference."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .backbone import file_id
from .file_cell import Choice,matches
from .file_scene import derive
from .sight import retina


@dataclass
class Batch:
    first: torch.Tensor
    second: torch.Tensor
    preference: torch.Tensor
    truth: Choice
    twins: torch.Tensor
    clusters: tuple
    info: dict

    def signals(self):
        return self.first,self.second,self.preference


def group(rows):
    # Group for scoring only. Every cluster is the 12 operations for one
    # title (2 directions x 2 commands x 3 situations). Recordings are
    # randomly permuted. The pilot, course and held sets have separate titles.
    tracks = defaultdict(list)
    for i,r in enumerate(rows):
        if (r["side"] not in (0,1) or r["command"] not in ("copy","cut")
                or r["kind"] not in ("paste","typing","pause")):
            raise ValueError("unidentified trial")
        tracks[(r["side"],r["command"],r["kind"])].append(i)
    if len(tracks)!=12 or len(set(map(len,tracks.values())))!=1:
        raise ValueError("unbalanced collection")
    return tracks


def genome(root):
    # Recover grouping by visible source file, using the registrar's
    # randomized evaluation plan. Names, folder paths and labels never
    # enter the vision model. A detached recording must include group IDs.
    labels = (root/"groups.json")
    meta = json.loads(labels.read_bytes())
    return meta["values"],file_id(labels)


def load(root,split):
    manifest = root/"results.json"
    document = json.loads(manifest.read_bytes())
    if document["tag"]!=split:
        raise ValueError("recording split mismatch")
    rows = document["rows"]
    group(rows)
    subjects,checksum = genome(root)
    lookup = {}
    if len(subjects)!=len(rows) or any(type(x)!=int for x in subjects):
        raise ValueError("invalid cluster pairing")
    for i,(r,j) in enumerate(zip(rows,subjects,strict=True)):
        key = (j,r["side"],r["command"],r["kind"])
        if key in lookup:
            raise ValueError("duplicated scene")
        lookup[key] = i
    frame1,frame2,preference,answers,groups,twins = [],[],[],[],[],[]
    for i,(row,j) in enumerate(zip(rows,subjects,strict=True)):
        where = root/str(i)
        if json.loads((where/"audit.json").read_bytes())!=row:
            raise ValueError("trial manifest mismatch")
        screens = []
        for k,digest in enumerate(row["hashes"]):
            with Image.open(where/f"{k}.png") as im:
                if im.mode!="RGB" or hashlib.sha256(im.tobytes()).hexdigest()!=digest:
                    raise ValueError("frame digest changed")
                screens.append(np.asarray(im))
        if len(screens)!=4:
            raise ValueError("four observations required")
        a,b = retina(*screens[:2]),retina(*screens[2:])
        other = "copy" if row["command"]=="cut" else "cut"
        twin = lookup[(j,row["side"],other,row["kind"])]
        for wanted in (0,1):
            frame1.append(a)
            frame2.append(b)
            preference.append(wanted)
            answers.append(derive(tuple(row["receipts"]),wanted))
            groups.append((j,row["side"],row["command"],row["kind"]))
            twins.append(2*twin+wanted)
    labels = Choice(torch.tensor([x.language for x in answers]),
                    torch.tensor([x.paths for x in answers],dtype=torch.float32),
                    torch.tensor([x.action for x in answers]))
    if any(twins[v]!=i for i,v in enumerate(twins)):
        raise ValueError("pair misalignment")
    info = dict(source=file_id(__file__),input=file_id(manifest),groups=checksum,collector=document["version"],
                tag=split,seconds=document["elapsed"],count=len(rows),clusters=len(set(subjects)),
                no_motion_first=sum(float(a[1].sum())==0 for a in frame1[::2]),
                no_motion_later=sum(float(a[1].sum())==0 for a in frame2[::2]))
    return Batch(torch.stack(frame1),torch.stack(frame2),torch.tensor(preference),labels,
                 torch.tensor(twins),tuple(groups),info)


def score(y,desk):
    ok = matches(y,desk.truth)
    both = ok.reshape(-1,2,4).all(1)
    changes = ((y.forecast[::2]-y.forecast[1::2]).abs().amax(1)>1.e-6)
    groups = desk.clusters[::2]
    if len(both)!=len(groups):
        raise ValueError("one pair of preferences per trial")
    mates = desk.twins[::2]//2
    outcomes = {}
    for event in ("paste","typing","pause"):
        ids = torch.tensor([v[-1]==event and v[2]=="copy" for v in groups])
        expect = (desk.truth.forecast[::2][ids]!=desk.truth.forecast[::2][mates[ids]]).any(1)
        paired = (both[ids]&both[mates[ids]])
        outcomes[event] = dict(n=int(ids.sum()),changed_truth=int(expect.sum()),
                               all=paired.sum(0).tolist())
    per_cluster = {}
    for k in sorted(set(v[0] for v in groups)):
        present = torch.tensor([v[0]==k for v in groups])
        per_cluster[str(k)] = [int(present.sum()),int(both[present,-1].sum())]
    return dict(trials=len(groups),single=ok.sum(0).tolist(),preferences=both.sum(0).tolist(),
                forecast_sensitive=int(changes.sum()),by_pair=outcomes,by_title=per_cluster,
                brier=float((y.forecast.sigmoid()-desk.truth.forecast).square().mean()))
