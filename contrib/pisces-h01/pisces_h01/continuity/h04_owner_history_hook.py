"""Local owner hook for already authorized Job native history.
Trusted owner may opt in to a synchronous data-only callback. No new source
read, action permission, manifest mutation, scheduling, persistence or model
call. Callback must not implement external effects or long-running work."""
from .h04_owner_returned_history import trajectory_from_returned
def offer_returned_history(job,result,refs):
    observer=getattr(job.b,"h04_history_observer",None)
    if observer is None or result.get("kind")!="native":return None
    # Existing real Job authorization and deadline. These guards are outside
    # local diagnostic exception handling; expiry must still stop access.
    job.check()
    try:
        packet=trajectory_from_returned(result,refs)
        # Only immutable data values and already-returned exact source refs.
        # No Job/Gateway/Store handle crosses into callback argument.
        envelope=dict(packet=packet,thread=job.u["thread"],request=job.u["request"],
                      grant=job.u["grant"],role=job.u["role"],run=job.run,
                      authority=None,current_dispatch_authorized=False,
                      meaning="observed_read_result_not_verified_work_or_skill")
    except Exception:
        envelope=None
    advisory = None
    if envelope is not None:
        job.check()
        try:
            value = observer(envelope)
            # A diagnostic hook cannot inject an arbitrary model response.
            owner = getattr(job.g, "cwm", None)
            if owner is not None and observer == owner.history:
                advisory = value
        except Exception:
            pass  # optional local advisory failure cannot stop ordinary work
    job.check()
    return advisory
