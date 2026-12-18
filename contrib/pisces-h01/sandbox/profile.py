"""A local research profile; never modifies the stock Docker broker or takes a host shell."""
import hashlib
import os
from pathlib import Path
import shutil

from pisces_h01.budget import BASE, GATE
from pisces_h01.codec import require

SHELLM = "d3e494b41732f90b8670f6716c92fce8dd8b8cf8d4c96361e93e7f3ff46dce92"
TRAJ = "12238438649a140c6a6a7c3ee354b4282cd481a925a3048aef1fd860355d2298"


def install(native, control, *, integrated=True):
    """Only for a fresh, authorized synthetic trial; never for a general user environment."""
    env = native.env
    require(not control.cfg["external_delivery_enabled"]
            and env["SHELLM_ENV"] == "local" and env["SHELLM_THINKER_ENV"] == "local"
            and env["LLM_PROVIDER"] == "adapter" and control.identity == native.id
            and native.home == Path(env["HOME"]) and not (native.home / ".env").exists(),
            "lab_required")
    repo = native.repo
    for tool, digest in (("shellm", SHELLM), ("traj", TRAJ)):
        require(hashlib.sha256((repo / "bin" / tool).read_bytes()).hexdigest() == digest,
                "unpinned_shellm")
    require(shutil.which("bwrap") and os.access(BASE / "sandbox/bash", os.X_OK), "sandbox_required")
    env.update(PATH=f"{repo}/bin:{BASE}/sandbox:{repo}/tools:/usr/bin:/bin",
               HEADLONG_H01_CONTROL=str(control.directory),
               HEADLONG_H01_LAB_REPO=str(repo),
               HEADLONG_HOME=str(native.id / ".shellm"),
               LLM_ADAPTER=str(GATE))
    require(shutil.which("bash", path=env["PATH"]) == str(BASE / "sandbox/bash")
            and shutil.which("traj", path=env["PATH"]) == str(repo / "bin/traj"), "sandbox_path")
    if integrated and control.cfg["h01_enabled"]:
        env["HEADLONG_H01_HOOK"] = str(BASE / "admin/headlong-h01-boundary")
        # Use the native nonblocking dispatcher timer. Every resting level,
        # including a restored high level, has the same five-second delay.
        env.update(MONOLITH_BACKOFF_BASE="5", MONOLITH_BACKOFF_HOLD="1",
                   MONOLITH_BACKOFF_FACTOR="1", MONOLITH_BACKOFF_CAP="5",
                   MONOLITH_THOUGHT_CAP="5")


def preflight():
    """Probe the real namespace and seccomp requirements without touching any identity."""
    import subprocess
    import tempfile
    from .execute import filter_fd

    result = {"binary": os.access("/usr/bin/bwrap", os.X_OK), "seccomp": False,
              "kernel_children": Path("/proc/thread-self/children").is_file(),
              "namespaces": False, "nonroot": os.geteuid() != 0}
    try:
        with tempfile.TemporaryFile() as filt:
            filter_fd(filt)
            result["seccomp"] = True
            if result["binary"] and result["nonroot"]:
                trial = subprocess.run(
                    ["/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--new-session",
                     "--disable-userns", "--die-with-parent", "--cap-drop", "ALL",
                     "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
                     "--ro-bind", "/usr/lib64", "/usr/lib64", "--symlink", "usr/bin", "/bin",
                     "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                     "--proc", "/proc", "--dev", "/dev", "--seccomp", str(filt.fileno()),
                     "--", "/usr/bin/true"], cwd="/", env={"PATH": "/usr/bin:/bin"},
                    stdin=subprocess.DEVNULL, capture_output=True, timeout=5, pass_fds=(filt.fileno(),))
                result["namespaces"] = trial.returncode == 0
    except Exception:
        # Distinguish an unusable lab from an intact read-only projection.
        pass
    result["isolated_blocks"] = all(result[k] for k in ("nonroot", "binary", "seccomp", "namespaces"))
    result["live_ready"] = result["isolated_blocks"] and result["kernel_children"]
    return result
