"""Bounded, explicitly requested, in-memory handoff of a live sensor.

This module only reads standard input. It never starts a device, starts
an owner, sends an action, rewrites a timestamp or creates a second history.
The input operator may opt in to buffering during a planned controller
upgrade. A normal stop and the durable PAUSE marker both end the relay.
"""
from collections import deque
import json
import os
from pathlib import Path
from threading import Condition,Thread
import time


GRACE = 1800
CAPACITY = 32*1024*1024


def migration_marker(root,epoch):
    path = Path(root)/("relay-upgrade-"+str(epoch)+".json")
    if path.is_symlink():
        raise ValueError("invalid relay marker")
    from .intent import write_private
    write_private(path,dict(epoch=epoch,expires=time.time()+GRACE))


def upgrading(root,epoch):
    path = Path(root)/("relay-upgrade-"+str(epoch)+".json")
    if path.is_symlink() or not path.exists():
        return False
    try:
        info = json.loads(path.read_bytes())
        return info["epoch"]==epoch and 0<=info["expires"]-time.time()<=GRACE
    except (KeyError,ValueError,TypeError,OSError):
        return False


class Buffer:
    def __init__(self):
        self.cv = Condition()
        self.items = deque()
        self.size = self.maximum = 0
        self.closed = False
        self.error = None

    def put(self,line):
        with self.cv:
            if self.size+len(line)>CAPACITY or len(self.items)>=8192:
                raise ValueError("live buffer full")
            self.items.append((time.time_ns()//1000,line))
            self.size += len(line)
            self.maximum = max(self.maximum,len(self.items))
            self.cv.notify()

    def read(self,source,limit):
        try:
            while True:
                line = source.readline(limit+1)
                if not line:
                    return
                if len(line)>limit or not line.endswith(b"\n"):
                    raise ValueError("interrupted or oversized observation")
                self.put(line)
        except (OSError,ValueError) as error:
            self.error = error
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify()

    def first(self):
        with self.cv:
            if self.items:
                return self.items[0]
            if self.closed:
                if self.error:
                    raise self.error
                return None
            self.cv.wait(.18)
            return False

    def ack(self):
        with self.cv:
            self.size -= len(self.items.popleft()[1])


def ingest(root,stream,source,limit,request,after=0,*,perception=None):
    """Retry the original observation ID only. An action is never retried."""
    root = Path(root).resolve(strict=True)
    if root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077 or not 0<=after<2**48:
        raise ValueError("private destination and owner boundary required")
    path = root/"control.sock"
    q = Buffer()
    if perception is None:
        Thread(target=q.read,args=(source,limit),daemon=True).start()
    else:
        Thread(target=perception.read,args=(q,source,limit),daemon=True).start()
    accepted = duplicates = reconnects = 0
    epoch = None
    longest = 0.
    waiting = False
    while True:
        if (root/"PAUSE").exists():
            raise ValueError("sensor stopped by pause")
        entry = q.first()
        if entry is None:
            return dict(accepted=accepted,duplicates=duplicates,high_water=q.maximum,
                        reconnected=reconnects,max_delay_s=round(longest,4),recorded=False)
        if not entry:
            continue
        arrived,line = entry
        lag = time.time()-arrived/1e6
        if not 0<=lag<GRACE:
            raise ValueError("owner handoff exceeded the live buffer")
        if accepted==0 and not waiting:
            print(json.dumps(dict(source_active=True,first_arrival=arrived)),flush=True)
            waiting = True
        try:
            if epoch is None:
                state = request(path,dict(command="status"),timeout=5)["neural"]
                if state["paused"]:
                    raise ValueError("sensor stopped by pause")
                if state["owner_epoch"]<=after:
                    time.sleep(.2)
                    continue
                if state["mode"]!="attached":
                    raise ValueError("live input not authorized")
                epoch = state["owner_epoch"]
                reconnects += int(accepted>0)
            response = request(path,dict(command="sense",stream=stream,
                             packet=json.loads(line),recorded=False,
                             relay_at=arrived,for_owner=epoch),timeout=20)
        except (OSError,json.JSONDecodeError) as exc:
            if ((epoch is not None and not upgrading(root,epoch)) or
                    (epoch is None and not after) or isinstance(exc,json.JSONDecodeError) and exc.doc):
                raise ValueError("live relay disconnected") from exc
            if epoch is not None:
                after = epoch
                epoch = None
            time.sleep(.2)
            continue
        if response.get("status")=="different_owner" and upgrading(root,epoch):
            after,epoch = epoch,None
            continue
        if response.get("status")!="accepted":
            raise ValueError("live observation not admitted")
        if response.get("listen") and perception is not None:
            perception.review.ask(response["listen"])
        accepted += 1
        duplicates += int(response.get("duplicate",False))
        longest = max(longest,lag)
        q.ack()
