"""Disposable non-networked worker for a real sealed checkpoint, with no model."""
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "/repo/contrib/pisces-h01")
from pisces_h01 import budget
from pisces_h01.codec import canonical, parse, require
from pisces_h01.config import Control
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.threads import Threads
from sandbox import continuity_vault as cv, vault

home = Path(os.environ["HOME"])
require(os.geteuid() and home == Path.cwd() and home.parent == Path("/tmp") and
        Path("/checkpoints").is_mount(), "sealed")
info = parse(sys.stdin.buffer.read(4096))
guard = info["guard"]
require(home.name == "h01-"+guard["instance"], "scope")
seq = vault.generation(Path("/checkpoints"))
if info.get("inspect"):
    vault._copy(Path("/checkpoints")/f"v{seq}", home)
    print(canonical(cv.inspect(Control(home/"private"), guard, seq)))
    sys.exit(0)
root = vault.restore(home, Path("/checkpoints"), False)
c = Control(home/"private")
budget.create(c.directory, "offline-h01", max_calls=1, max_seconds=60, max_output=64)
with Journal(c).owner(guard["instance"], uuid4(), domain="synthetic") as j:
    th = Threads(j)
    if not info.get("thread"):
        tid = th.open(delta={"open": info["alternatives"], "page": "Alternative accounts",
                             "discarded": ["no instrument"]})
    else:
        tid = info["thread"]
        work = th.portable(tid)["workset"]["material"]
        th.revise(tid, th.get(tid)[0].version,
                  {"note": work["open"][1]+" | "+work.get("note", work["page"])})
    cv.checkpoint(j, guard, seq+1, "policy.1", ["synthetic"])
    digest = j.checksum()
budget.pause(c.directory)
require(replay(c).checksum() == digest, "digest")
print(canonical(dict(root=root, thread=tid, epoch=j.epoch, digest=digest,
                     note=th.get(tid)[1].data["material"].get("note"))))
