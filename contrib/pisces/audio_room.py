"""Local synthetic output only. No host audio server, physical devices or microphone."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import tempfile
import time

SINK = "practice"
MONITOR = SINK+".monitor"
RAW = ["--raw", "--format=s16le", "--rate=16000", "--channels=1", "--latency-msec=40"]


def close(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=4)
        except sp.TimeoutExpired:
            process.kill()
            process.wait(timeout=4)


def paths(usr):
    library = usr/"lib/x86_64-linux-gnu"
    modules, = (usr/"lib").glob("pulse-*/modules")
    return dict(PATH=str(usr/"bin")+":/usr/bin", LANG="C.UTF-8",
                LD_LIBRARY_PATH=os.pathsep.join(map(str, (library, library/"pulseaudio", modules)))), modules


@contextmanager
def room(usr):
    if [name for _, name in socket.if_nameindex()] != ["lo"]:
        raise RuntimeError("use a separate network namespace")
    with tempfile.TemporaryDirectory(prefix="ps-room-") as temp:
        address = temp+"/control"
        env, modules = paths(usr.resolve())
        env.update(HOME=temp, XDG_RUNTIME_DIR=temp, PULSE_RUNTIME_PATH=temp, PULSE_STATE_PATH=temp)
        args = ["pulseaudio", "-n", "--daemonize=no", "--realtime=no", "--high-priority=no",
                "--use-pid-file=no", "--exit-idle-time=-1", "--disable-shm=yes", "--log-target=stderr",
                "--disallow-module-loading=yes", "--dl-search-path="+str(modules),
                "--load=module-null-sink sink_name="+SINK+" rate=48000 channels=2 format=s16le",
                "--load=module-native-protocol-unix socket="+address]
        server = sp.Popen(args, env=env, stdout=sp.DEVNULL)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("isolated playback server quit")
                if Path(address).is_socket():
                    break
                time.sleep(.025)
            else:
                raise RuntimeError("isolated playback socket unavailable")
            # Use the named local socket for every client, including the referee.
            env["PULSE_SERVER"] = "unix:"+address
            config = {}
            for item, expected in (("sinks", SINK), ("sources", MONITOR)):
                raw = sp.check_output(["pactl", "--format=json", "list", item], env=env, timeout=5)
                devices = json.loads(raw)
                if len(devices) != 1 or devices[0]["name"] != expected:
                    raise ValueError("unexpected audio device")
                config[item] = {k: devices[0][k] for k in ("name", "sample_specification")}
            yield env, config
        finally:
            close(server)


if __name__ == "__main__":
    import sys
    with room(Path(sys.argv[1])) as (_, setup):
        print(json.dumps(setup, indent=2))
