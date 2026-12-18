"""Inside the optional, isolated lab shell. A per-command FD can only request a native append."""
import os
import socket

from .codec import Rejected, canonical, parse, require, uid

MAX_REQUEST = 24 * 1024


def submit(row):
    raw = canonical(row).encode()
    require(len(raw) <= MAX_REQUEST, "append_size")
    # No listening port, named socket, path or caller-chosen operation.
    with socket.socket(fileno=os.dup(int(os.environ["HEADLONG_H01_APPEND_FD"]))) as fd:
        require(fd.type == socket.SOCK_SEQPACKET, "append_transport")
        fd.settimeout(10)
        fd.sendall(raw)
        result = parse(fd.recv(512))
    if "refused" in result:
        raise Rejected(result["refused"])
    return uid(result["id"])
