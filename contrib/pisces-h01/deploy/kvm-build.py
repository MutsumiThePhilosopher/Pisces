"""Build the guest from a clean system-only mount. No HOME, /etc or site packages."""
from pathlib import Path
import os
import re
import shutil
import stat
import subprocess
import sys

TOOLS = """
bash dash basename dirname cat chmod chown cmp cp cut date dd df diff du echo env expand expr
false file find flock fmt fold getconf grep head hostname iconv id join jq kill less ln ls man
mawk md5sum mkdir mkfifo mktemp mount mv nice nl nohup nproc numfmt od paste pgrep pkill pr
prlimit ps pwd readlink realpath rev rm rmdir sed seq setsid setpriv sha1sum sha256sum shuf
sleep sort split stat stdbuf strings tac tail tar tee test timeout touch tr true truncate uname
uniq wc which whoami xargs yes bwrap cksum dircolors sync uname uptime printenv printf unshare
""".split()
OPTIONAL = {"less", "man", "strings", "file", "which", "hostname", "numfmt", "uptime",
            "dircolors", "chown", "expand", "getconf", "fmt", "fold", "nice", "pr"}
ROOT = Path("/scratch/root")
ARCH = "x86_64-linux-gnu"


def copy(source, dest=None):
    target = ROOT / str(dest or source).lstrip("/")
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        target.chmod(0o755 if os.access(source, os.X_OK) else 0o644)
    return target


def uid_files():
    """Only guest binaries and a synthetic locked account. No host configuration."""
    # The test runs from UID 0 inside the guest, sudo is ordinary mode 0755.
    # Host /etc, a shadow database and installed PAM rules are never imported.
    modules = [Path("/usr/lib")/ARCH/"security"/f"{name}.so"
               for name in ("pam_rootok", "pam_unix", "pam_deny")]
    modules += [Path("/usr/libexec/sudo")/name for name in ("libsudo_util.so.0","sudoers.so")]
    for item in modules:
        copy(item)
    return modules


def uid_policy():
    # Build these files exclusively in the unprivileged mount namespace.
    if ROOT != Path("/scratch/root") or os.geteuid() in (0, 1001):
        raise RuntimeError("private builder required")
    with (ROOT/"etc/passwd").open("a") as out:
        out.write("shellm:!:1001:1001:Guest service:/home/shellm:/bin/bash\n")
    with (ROOT/"etc/group").open("a") as out:
        out.write("shellm:x:1001:\n")
    (ROOT/"etc/hosts").write_text("127.0.0.1 localhost h01-guest\n")
    (ROOT/"etc/nsswitch.conf").write_text("passwd: files\ngroup: files\nshadow: files\nhosts: files\n")
    # system passwd uses 'x' for root. pam_unix must find an account record
    # even when the guest has no password login or interactive console.
    shadow = ROOT/"etc/shadow"
    shadow.write_text("root:!:1:0:99999:7:::\nshellm:!:1:0:99999:7:::\nlab:!:1:0:99999:7:::\n")
    shadow.chmod(0o600)
    (ROOT/"etc/pam.d").mkdir()
    (ROOT/"etc/pam.d/sudo").write_text("auth required pam_rootok.so\n"
        "account required pam_unix.so\nsession required pam_unix.so\npassword required pam_deny.so\n")
    policy = ROOT/"etc/sudoers"
    policy.write_text("Defaults env_reset\nroot ALL=(shellm) NOPASSWD: /bin/bash\n")
    policy.chmod(0o440)
    (ROOT/"home/shellm").mkdir()
    (ROOT/"usr/lib/git-core").mkdir()
    for name in ("upload-pack","receive-pack","upload-archive"):
        for folder in ("usr/lib/git-core", "usr/bin"):
            (ROOT/folder/("git-"+name)).symlink_to("/usr/bin/git")
    # Actual executable and dependencies must all have no special mode bits.
    if stat.S_IMODE((ROOT/"usr/bin/sudo").stat().st_mode) != 0o755:
        raise RuntimeError("unexpected guest mode")


def pack(mode):
    if (os.geteuid() == 0 or Path.cwd() != Path("/scratch") or
            not Path("/emulator/usr/bin/qemu-system-x86_64").is_file() or ROOT.exists()):
        raise RuntimeError("private mount required")
    os.umask(0o022)
    ROOT.mkdir()
    for path in ("etc", "usr/bin", "usr/lib", "usr/lib64", "usr/share", "dev", "proc",
                 "tmp", "sys", "run", "root", "home", "var/tmp"):
        (ROOT / path).mkdir(parents=True, exist_ok=True)
    for folder in ("bin", "lib", "lib64"):
        (ROOT / folder).symlink_to("usr/"+folder)
    for link, dest in (("sh", "dash"), ("awk", "mawk"), ("python3", Path(sys.executable).resolve().name)):
        (ROOT / "usr/bin" / link).symlink_to(dest)
    extra = ["sudo", "git", "install", "who", "tty"] if mode == "uid" else []
    for name in sorted(set(TOOLS+extra)):
        path = Path("/usr/bin") / name
        if not path.is_file() and name in OPTIONAL:
            continue
        copy(path)
    py = Path(sys.executable).resolve()
    copy(py)
    base = Path("/usr/lib") / py.name
    if not re.fullmatch("python3[.][0-9]+", py.name) or not base.is_dir():
        raise RuntimeError("system python required")
    for path in base.rglob("*"):
        if (path.is_file() and path.suffix in (".py", ".so") and not path.is_symlink()
                and not {"dist-packages", "site-packages", "__pycache__"}.intersection(path.parts)):
            copy(path)
    libs = [Path("/usr/lib") / ARCH / "libseccomp.so.2"]
    if mode == "uid":
        libs += uid_files()
    files = [p for p in (ROOT / "usr/bin").glob("*") if not p.is_symlink()]
    files += list((ROOT / "usr/lib").rglob("*.so"))
    names = [str(Path("/") / p.relative_to(ROOT)) for p in files] + [str(p) for p in libs]
    # Only signed system binaries. No file generated by an agent is examined by ldd.
    output = subprocess.run(["/usr/bin/ldd", *names], text=True, capture_output=True, timeout=40)
    if "not found" in output.stdout:
        raise RuntimeError("guest library missing")
    for entry in re.findall(r"(?:^|[ \t])(/(?:usr/)?lib(?:64)?/[a-zA-Z0-9+_.-]+(?:/[a-zA-Z0-9+_.-]+)*)"
                            r" +\(", output.stdout, flags=re.MULTILINE):
        libs.append(Path(entry))
    for path in set(libs):
        copy(path)
    for path in (Path("/usr/lib")/ARCH/"coreutils/libstdbuf.so", Path("/usr/libexec/coreutils/libstdbuf.so")):
        if path.is_file():
            copy(path)
    (ROOT / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/bash\nlab:x:65534:65534:lab:/tmp/lab:/bin/bash\n")
    (ROOT / "etc/group").write_text("root:x:0:\nlab:x:65534:\n")
    (ROOT / "etc/hosts").write_text("127.0.0.1 localhost\n")
    if mode == "uid":
        uid_policy()
    (ROOT / "test-mode").write_text(mode+"\n")
    shutil.copytree("/repo", ROOT / "repo", symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    copy("/repo/contrib/pisces-h01/deploy/kvm-init", "init")
    for path in ROOT.rglob("*"):
        if not path.is_symlink() and path.stat().st_mode & (stat.S_ISUID | stat.S_ISGID):
            raise RuntimeError("privileged guest executable")
    with open("/scratch/guest.cpio", "xb") as out:
        entries = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")]
        data = b"\0".join(os.fsencode(x) for x in sorted(entries)) + b"\0"
        subprocess.run(["/usr/bin/cpio", "-o", "-0", "-H", "newc", "--quiet", "--owner=0:0"],
                       input=data, stdout=out, cwd=ROOT, timeout=20, check=True)


if __name__ == "__main__":
    pack(sys.argv[1])
