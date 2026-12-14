"""Private QEMU firmware/installer trial. No host shares, network or remote display."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

from windows_setup import make_media


def wait_for(path, proc):
    for _ in range(150):
        if proc.poll() is not None:
            raise RuntimeError(f"child exited with {proc.returncode}")
        if path.exists():
            return
        time.sleep(.1)
    raise TimeoutError(path)


def command(stream, name, *, events=None, **args):
    stream.write((json.dumps(dict(execute=name, arguments=args)) + "\n").encode())
    while True:
        row = json.loads(stream.readline())
        if "event" in row and events is not None:
            events.append(row["event"])
        if "error" in row:
            raise RuntimeError(row)
        if "return" in row:
            return row["return"]


def check_kvm(stream, events):
    if not command(stream, "query-kvm", events=events)["enabled"]:
        raise RuntimeError("KVM not enabled")
    status = command(stream, "query-status", events=events)["status"]
    if status in {"internal-error", "guest-panicked", "io-error"}:
        raise RuntimeError(f"KVM guest stopped: {status}")


def validate_resume(state):
    if state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise ValueError("private guest directory required")
    for name in ("disk.qcow2", "vars.fd", "tpm2-00.permall"):
        path = state / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"missing or invalid guest state: {name}")
    for name in ("control.sock", "tpm.sock"):
        if (state / name).exists():
            raise ValueError("guest socket present, verify shutdown before resuming")


def run(prefix, state, iso, seconds, install=False, resume=False, sound_bank=None, sound_digest=None,
        *, kvm=False, capture_only=False):
    if capture_only and sound_bank is not None:
        raise ValueError("capture-only cannot match audio references")
    references = None
    if sound_bank is not None or sound_digest is not None:
        if not resume or not sound_bank or not sound_digest or not sound_bank.is_file() or sound_bank.is_symlink():
            raise ValueError("sound references require a regular file, pinned digest and resume")
        from sound_transfer import MAX_BYTES, unpack
        with sound_bank.open("rb") as stream:
            references = unpack(stream.read(MAX_BYTES + 1), sound_digest)
    if resume and (iso or install):
        raise ValueError("resume never attaches installation media")
    if install and (not iso or iso.stat().st_size != 5274607616):
        raise ValueError("expected complete zh-CN LTSC evaluation media")
    os.umask(0o077)
    if not resume:
        state.mkdir(mode=0o700)
    else:
        validate_resume(state)
    with (state / "vm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = Path.cwd()
        try:
            os.chdir(state)
            launch(prefix, iso, seconds, install, resume, references, kvm, capture_only)
        finally:
            os.chdir(previous)


def launch(prefix, iso, seconds, install, resume, references, kvm, capture_only):
    if not capture_only:
        from vm_senses import GuestAudio, GuestView, listen
    lib = prefix / "lib/x86_64-linux-gnu"
    env = dict(PATH="/usr/bin:/bin", LD_LIBRARY_PATH=f"{lib}:{lib}/swtpm", QEMU_MODULE_DIR=str(lib/"qemu"))
    fw = prefix / "share/OVMF"
    if resume:
        subprocess.run([prefix/"bin/qemu-img", "info", "-f", "qcow2", "disk.qcow2"], env=env, check=True)
        for name in ("powerdown.request", "output.wav", "screen.ppm"):
            if Path(name).exists():
                Path(name).rename(f"{name}.{time.time_ns()}")
    else:
        shutil.copyfile(fw/"OVMF_VARS_4M.ms.fd", "vars.fd")
        subprocess.run([prefix/"bin/qemu-img", "create", "-f", "qcow2", "disk.qcow2", "80G"], env=env, check=True)
    args = [prefix/"bin/qemu-system-x86_64", "-L", prefix/"share/qemu", "-L", prefix/"share/seabios",
            "-machine", "q35,smm=on", "-accel", "kvm" if kvm else "tcg,thread=multi", "-cpu", "host" if kvm else "max",
            "-smp", "2", "-m", "4096",
            "-global", "driver=cfi.pflash01,property=secure,value=on",
            "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={fw}/OVMF_CODE_4M.ms.fd",
            "-drive", "if=pflash,format=raw,unit=1,file=vars.fd",
            "-drive", "file=disk.qcow2,format=qcow2,if=ide,discard=unmap",
            "-chardev", "socket,id=tpm,path=tpm.sock", "-tpmdev", "emulator,id=vtpm,chardev=tpm",
            "-device", "tpm-tis,tpmdev=vtpm", "-device", "qemu-xhci", "-device", "usb-tablet",
            "-device", "usb-kbd", "-nic", "none", "-display", "none", "-monitor", "none",
            "-qmp", "unix:control.sock,server=on,wait=off", "-audiodev", "wav,id=audio,path=output.wav,out.frequency=16000,out.channels=1,out.format=s16",
            "-device", "ich9-intel-hda", "-device", "hda-output,audiodev=audio"]
    if iso:
        args.extend(["-cdrom", iso, "-boot", "once=d"])
    if install:
        make_media(prefix, env)
        args.extend(["-drive", "file=setup.iso,id=answer,if=ide,index=3,media=cdrom,readonly=on,format=raw"])
    with subprocess.Popen([prefix/"bin/swtpm", "socket", "--tpm2", "--tpmstate", "dir=.",
                           "--ctrl", "type=unixio,path=tpm.sock"], env=env) as tpm:
        try:
            wait_for(Path("tpm.sock"), tpm)
            with subprocess.Popen(args, env=env) as vm:
                try:
                    wait_for(Path("control.sock"), vm)
                    with socket.socket(socket.AF_UNIX) as sock:
                        sock.settimeout(15)
                        sock.connect("control.sock")
                        with sock.makefile("rwb", buffering=0) as stream:
                            print(json.loads(stream.readline())["QMP"]["version"], flush=True)
                            command(stream, "qmp_capabilities")
                            print(command(stream, "query-tpm"), flush=True)
                            if install:
                                operations = {row["name"] for row in command(stream, "query-commands")}
                                if "eject" not in operations:
                                    raise RuntimeError("QEMU must support ejecting the answer CD")
                            if not capture_only:
                                view, audio = GuestView(), GuestAudio(references)
                            tick = 0
                            ejected = False
                            events = []
                            power_requested = False
                            while install or resume or tick < seconds:
                                tick += 1
                                time.sleep(1)
                                if vm.poll() is not None:
                                    if vm.returncode:
                                        raise RuntimeError(f"QEMU exit {vm.returncode}")
                                    return
                                if kvm and (tick == 1 or tick % 5 == 0):
                                    check_kvm(stream, events)
                                if iso and tick <= (6 if kvm else 16):
                                    command(stream, "send-key", keys=[{"type":"qcode", "data":"spc"}])
                                if install or resume:
                                    if install and "RESET" in events and not ejected and Path("disk.qcow2").stat().st_size > 2**30:
                                        command(stream, "eject", device="answer", force=True)
                                        ejected = True
                                        print("Detached installation answers", flush=True)
                                    events.clear()
                                    if Path("powerdown.request").exists() and not power_requested:
                                        command(stream, "system_powerdown")
                                        power_requested = True
                                    if shutil.disk_usage(".").free < 4 * 2**30:
                                        command(stream, "stop")
                                        print("Paused for low disk space", flush=True)
                                        while shutil.disk_usage(".").free < 5 * 2**30:
                                            time.sleep(10)
                                        command(stream, "cont")
                                    if tick % 5:
                                        continue
                                command(stream, "screendump", events=events, filename="frame.ppm")
                                os.replace("frame.ppm", "screen.ppm")
                                if capture_only:
                                    continue
                                with open("observations.jsonl", "a") as observations:
                                    row = dict(view.sample("screen.ppm", audio, "output.wav", time.monotonic()), at=time.time())
                                    print(json.dumps(row), file=observations)
                            command(stream, "quit")
                            vm.wait(timeout=15)
                            if not capture_only:
                                print(listen("output.wav"), flush=True)
                finally:
                    if vm.poll() is None:
                        vm.terminate()
        finally:
            if tpm.poll() is None:
                tpm.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("--prefix", type=Path, default=Path("/usr"))
    parser.add_argument("--iso", type=Path)
    parser.add_argument("--seconds", type=int, choices=range(1, 601), metavar="1..600", default=20)
    parser.add_argument("--install-eval", action="store_true", help="install licensed evaluation on a fresh virtual disk")
    parser.add_argument("--resume", action="store_true", help="boot a stopped guest without setup media")
    parser.add_argument("--sound-bank", type=Path, help="optional acoustic reference file for resume")
    parser.add_argument("--sound-digest", help="independently approved SHA-256 for the reference file")
    parser.add_argument("--kvm", action="store_true", help="require KVM with host CPU")
    parser.add_argument("--capture-only", action="store_true", help="save private frames and PCM without running perception")
    opts = parser.parse_args()
    run(opts.prefix.resolve(), opts.state.resolve(), opts.iso.resolve(strict=True) if opts.iso else None, opts.seconds, opts.install_eval, opts.resume,
        opts.sound_bank, opts.sound_digest, kvm=opts.kvm, capture_only=opts.capture_only)
