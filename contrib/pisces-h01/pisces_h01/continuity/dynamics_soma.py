"""Read verified current native Soma measurement, not legacy budget authority."""
from .. import soma,events
from ..codec import Rejected,Fault
from ..runtime import session

def latest_disk(j):
    try:
        with session(j.control,now=j.clock) as r:
            x=soma.latest(r.db)
            if not x:
                return None,None
            sid=x["id"]
            step=r.store.ref(sid)
            try:
                b=events.verify(j.control,r.store.adapter.original(r.db,sid))
            except Rejected as exc:
                # Authenticated source corruption is not absent sensor data.
                raise Fault("h02_soma_integrity") from exc
            ts=b["observed_at"]; now=r.now()
            if (step["branch"]!=j.control.root or b["branch_id"]!=j.control.root
                or b["mode"]!="actual" or b["producer"]!="observer"
                or b["kind"]!="h01.soma.sampled" or b["event_id"]!=sid
                or not 0<=now-ts<=2*r.cfg["sample_interval_seconds"]*1000):
                return None,None
            p=b["payload"]; readings=p["readings"]
            if p["simulated"] or x["simulated"] or readings!=x["readings"] or x["ts"]!=ts:
                return None,None
            disk=readings.get("free_bytes",{})
            free=disk.get("value");floor=r.cfg["disk_floor_bytes"]
            if disk.get("sensor")!="statvfs" or type(free)!=int or free<0 or type(floor)!=int or floor<=0:
                return sid,None
            return sid,max(0.,1.-free/(4.*floor))
    except (Rejected,ValueError,KeyError,TypeError,OverflowError):
        return None,None
