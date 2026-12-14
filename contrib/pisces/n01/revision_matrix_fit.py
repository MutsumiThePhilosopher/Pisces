"""Train from seven-page readbacks of repeated experience with the same notice."""
import argparse
import json
from pathlib import Path
import sqlite3
import time

import torch

from . import revision_capture,revision_fit,revision_matrix,revision_news
from .backbone import file_id,resources
from .event_fit import load_model
from .file_grains import Glyphs
from .semantic import read_file


def applications(words,old):
    # The exercise harness is the only component with the transition rules.
    index = {s:k for k,group in enumerate(revision_news.COURSE) for s in group}
    size = len(old)
    pages = torch.zeros(len(words)*size,7,dtype=torch.bool)
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table diary (trial integer primary key,day integer check(day between 0 and 6))")
        rows = ((i*size+j,revision_news.shifted(previous,index[text]))
                for i,text in enumerate(words) for j,previous in enumerate(old))
        db.executemany("insert into diary values(?,?)",((i,d) for i,d in rows if d<7))
        for day in range(7):
            ids = [r[0] for r in db.execute("select trial from diary where day=?",(day,))]
            pages[ids,day] = True
    finally:
        db.close()
    return pages.reshape(len(words),size,7)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    features = read_file(args.fit,"fit")
    practice = read_file(args.dev,"dev")
    reader,meta = load_model(args.resolver,features.revision)
    centers = revision_capture.codebook(args.directions,args.resolver)
    tables,material = revision_capture.cached(args.features,"fit")
    other,_ = revision_capture.cached(args.features,"dev")
    pin = material["identity"]
    if (pin["directions"]!=file_id(args.directions) or pin["resolver"]!=file_id(args.resolver)
            or pin["revision"]!=features.revision or file_id(args.fit)!=meta["fit_sha256"]
            or file_id(args.dev)!=meta["dev_sha256"]):
        raise ValueError("incompatible material")
    train = revision_fit.prepare(features,reader,centers,tables,"fit")
    dev = revision_fit.prepare(practice,reader,centers,other,"dev")
    n = len(revision_news.COURSE)
    prior = train.former[::n]
    old_directions = train.basis[::n]
    observed = applications(train.words,prior.tolist())
    prototypes = torch.stack([train.initial[train.former==k].mean(0) for k in range(8)])
    # Convert the actual observed pages back into the already trained
    # calendar's latent coordinates, with missing pages as an eighth state.
    activity = torch.where(observed.any(-1),observed.long().argmax(-1),7)
    trained = revision_matrix.calibrate(centers,tables,Glyphs()(train.words),
                                        observed,old_directions,prototypes[activity])
    recipe = dict(source=file_id(__file__),identity=pin,samples=activity.numel(),
                  prior_histories=len(prior),notice_count=len(train.words),features=file_id(args.features),
                  weight_bytes=sum(t.numel()*t.element_size() for t in trained.state_dict().values()))
    record = revision_matrix.save(trained,args.output,recipe)
    actor = revision_matrix.restore(args.output,pin)
    ix = torch.arange(len(dev.target))
    cues = dev.material("strict",ix)[0]
    blank = dev.material("strict",ix,True)[0]
    conditions = actor.controls(cues,blank,dev.initial,dev.material("glyph",ix)[0])
    torch.testing.assert_close(conditions["matrix"],actor.strict(cues))
    scored = {k:revision_fit.evaluate(revision_fit.correct(reader,x,dev.target),dev.kinds)
              for k,x in conditions.items()}
    return dict(record=record,development=scored,elapsed=time.monotonic()-start,resources=resources(),
                scope="Seven-page calendar readings on every training notice and prior. Frozen semantic features. Development only.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for k in ("fit","dev","resolver","directions","features","output"):
        cli.add_argument(k,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
