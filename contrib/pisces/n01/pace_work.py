"""Real local archive work and process measurements for the resource study."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic_ns,thread_time_ns

from safetensors.torch import load,save
import torch

from .backbone import file_id
from .crossed_turn import Encoder
from .resident import Resident
from .weave_fit import restore


@dataclass(frozen=True)
class Snapshot:
    clock: int
    cpu: int
    waiting: int
    switches: int

    @classmethod
    def capture(cls):
        _,wait,n = map(int,Path("/proc/thread-self/schedstat").read_text().split())
        return cls(monotonic_ns(),thread_time_ns(),wait,n)

    def since(self,start):
        return dict(ms=(self.clock-start.clock)*1.e-6,cpu=(self.cpu-start.cpu)*1.e-6,
                    wait=(self.waiting-start.waiting)*1.e-6,slices=self.switches-start.switches)


def imprint(encoder,items):
    if not 1<=len(items)<=64 or any(len(row)!=encoder.mem.c.slots for row in items):
        raise ValueError("one bounded independent batch")
    # All material here is historical. There are no future requests in a batch.
    texts = [t for row in items for t,_ in row]
    times = torch.tensor([[v for _,v in row] for row in items])
    values = encoder.vector(texts).reshape(len(items),encoder.mem.c.slots,-1)
    return encoder.mem.packed(values,times,torch.ones_like(times,dtype=torch.bool)).contiguous()


def new_actor(paths):
    if len(paths)!=5:
        raise ValueError("expected four core weights and one selector")
    agent = Resident(*paths[:4])
    network,_ = restore(agent,paths[-1])
    stream = Encoder(agent,network,False)
    contract = sha256(" ".join(file_id(p) for p in paths).encode()).hexdigest()
    return stream,contract


class Archive:
    """Single-owner reversible scratch checkpoint. Stop always invalidates proposals."""

    def __init__(self,path,contract):
        self.root = Path(path)
        self.current = self.root/"current.safetensors"
        self.staging = self.root/"pending.safetensors"
        if (self.current.exists() or self.staging.exists() or len(contract)!=64 or
                self.current.is_symlink() or self.staging.is_symlink()):
            raise ValueError("private fresh directory and contract required")
        self.contract = contract
        self.version = 0
        self.digest = None
        self.halted = False

    def stop(self):
        self.halted = True

    def publish(self,state,version,check=lambda:True):
        if self.halted or version!=self.version or not check():
            return False
        if state.ndim!=3 or state.dtype!=torch.float32 or not torch.isfinite(state).all():
            raise ValueError("expected finite float state")
        content = save(dict(memory=state),metadata={"contract":self.contract,"serial":str(version+1)})
        mark = sha256(content).hexdigest()
        with self.staging.open("xb") as scratch:
            scratch.write(content)
            scratch.flush()
            os.fsync(scratch.fileno())
        if self.halted or version!=self.version or not check():
            self.staging.unlink()
            return False
        os.replace(self.staging,self.current)
        handle = os.open(self.root,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
        self.digest = mark
        self.version += 1
        return True

    @classmethod
    def resume(cls,path,contract,version,expected):
        if type(version) is not int or version<=0 or not expected:
            raise ValueError("no completed snapshot")
        current = Path(path)/"current.safetensors"
        if current.is_symlink():
            raise ValueError("unexpected link")
        data = current.read_bytes()
        if sha256(data).hexdigest()!=expected:
            raise ValueError("altered state")
        import json
        # The digest authenticates header and tensor together. Check the
        # header in memory so another file cannot be opened in between.
        end = int.from_bytes(data[:8],"little")+8
        metadata = json.loads(data[8:end])["__metadata__"]
        if metadata!={"contract":contract,"serial":str(version)}:
            raise ValueError("wrong process or generation")
        tensors = load(data)
        if list(tensors)!=["memory"] or not torch.isfinite(tensors["memory"]).all():
            raise ValueError("unknown state")
        return tensors["memory"]


@torch.inference_mode()
def perform(stream,archive,entries,*,check=lambda:True,audit=False):
    if archive.halted or not check():
        raise PermissionError("owner stopped")
    version = archive.version
    start = Snapshot.capture()
    memory = imprint(stream,entries)
    projected = Snapshot.capture()
    accepted = archive.publish(memory,version,check)
    end = Snapshot.capture()
    measured = end.since(start)
    measured.update(project_ms=projected.since(start)["ms"],accepted=accepted,
                    count=len(entries),bytes=memory.numel()*memory.element_size())
    if accepted and audit:
        newer = Archive.resume(archive.root,archive.contract,archive.version,archive.digest)
        if not torch.equal(newer,memory):
            raise ValueError("inconsistent memory")
        measured["restored_ms"] = Snapshot.capture().since(end)["ms"]
    return measured
