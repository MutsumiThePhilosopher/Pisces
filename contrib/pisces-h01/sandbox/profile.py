"""A local research profile; never modifies the stock Docker broker or takes a host shell."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from pisces_h01.budget import BASE, GATE
from pisces_h01.codec import require

M6_RESPONDER = "18ebcb04c2be8fe47139388e17a47a17c195b008a3988ffb09ff67efb9f43821"
M3_RESPONDER = "b2a7169b77a69e47ff91d16fd7132ce25d46a23983ddbc18d21e7ba7e629c5f3"
M3_STEP = "d4fc34244e78919f6381d5dce1cfd13071ab32a32fb79d696e3a480fc608d891"
V1_STEP = "5abb4547667e8145ebee599b3d692fea0a1f9977e32ba63e4a074ca9eede94be"
V1_COMMON = "807758d1c8fbfebae222d67cdbda81a4ea93769d6aefac55325babac2c3be997"
V1_RESPONDER = "0058ea1463ca2cc976cb8d7a872bcdac4e23ac80e851cfc30f806a1aaa98a325"
H00_SHELLM = "d3e494b41732f90b8670f6716c92fce8dd8b8cf8d4c96361e93e7f3ff46dce92"
SHELLM = "ec9ce257153a786f2620dde63be7876374958119be20b46021aa2d081237f73f"
STEP = "8763b8e29a03499a59e400e822e586df9a44d53191ab9cbe72ad23c999d70178"
MIXED_STEP = "9e7cd255e522708b3893af33cfc23f2dac48d8fc399e199066d2636a2fe51f78"
PREVIOUS_STEP = "aa46728b37c1c9e48fbab46a6b8a54667b7aa88b39ab1f3b27a75c2b3b0c5547"
STOCK_PROMPT = "9b1e442b9465aacbf2a34a5a82ad8bd04bf38db25bf241002ebe01fee947d070"
TRAJ = "12238438649a140c6a6a7c3ee354b4282cd481a925a3048aef1fd860355d2298"
STOCK_COMMON = "d42bc68eba9018cdf8c0c9d2de3c0cb0dff77d9bf1459478ce187b25d05dc60a"
COMMON = "809a83a886d9aabdf5d875ff7bd534cb5f82381c7e63b8c5edea31bc26d8ab89"
CONTEXT = "937c4d53aef59b088c778c54818fb643bf12ab619ec7cc855132aa548a1905bd"


PREVIOUS_RESPONDER = "a075f6a34ce7ba1e16fcf28d6edd3c2ccedae8fb0ffb95149a4387f33e13dad3"
RESPONDER = "3f1d3a80ed07f880eb1e3c44286173ac2ade9049a3a2855c8bd79b1b9a79badc"

DISPATCHER = "261d851d28aafed0658bc905ae98069500437c14fbd2ae5625586d1be2dcf135"

RECAP = "41d9417766f5c1572b69eab9b7e5a0ece1d76856445d2c9c747f2ac1ff7b4974"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_tree(native):
    """Use the live subscriptions and personal files without rewriting a saved thinker.

    identity new copies templates. On restore even HEAD advances leave those
    copies untouched. Only known stock code can be overlaid automatically.
    tmp is excluded from every persistent checkpoint.
    """
    source = native.id / "thinkers"
    require(source.resolve(strict=True) == source and not any(p.is_symlink() for p in source.rglob("*")),
            "thinker_tree")
    require(digest(source/"monolith/step") in (STEP, MIXED_STEP, PREVIOUS_STEP, V1_STEP, M3_STEP)
            and digest(source/"monolith/prompt.md") == STOCK_PROMPT
            and not (source/"monolith/shellm.md").exists(), "custom_thinker_review")
    step = native.repo/"thinkers/monolith/step"
    require(digest(step) == STEP, "unreviewed_step")
    common = native.repo/"thinkers/_lib/common.sh"
    require(digest(source/"_lib/common.sh") in (STOCK_COMMON, COMMON, V1_COMMON) and
            digest(common) == COMMON and digest(native.repo/"bin/context") == CONTEXT,
            "unreviewed_context")
    responder = native.repo/"thinkers/responder/step"
    require(digest(source/"responder/step") in (RESPONDER, PREVIOUS_RESPONDER, V1_RESPONDER, M3_RESPONDER, M6_RESPONDER) and
            digest(responder) == RESPONDER and digest(native.repo/"bin/thinkers") == DISPATCHER
            and digest(native.repo/"bin/recap") == RECAP,
            "unreviewed_responder")
    overlay = Path(tempfile.mkdtemp(dir=native.home/"tmp", prefix="run-"))/"thinkers"
    shutil.copytree(source, overlay)
    shutil.copy2(step, overlay/"monolith/step")
    shutil.copy2(responder, overlay/"responder/step")
    shutil.copy2(common, overlay/"_lib/common.sh")
    for name in ("prompt.md", "shellm.md"):
        shutil.copy2(BASE/"thinkers/monolith"/name, overlay/"monolith"/name)
    native.env.update(THINKERS_DIR=str(overlay), HEADLONG_H01_COGNITION="1")


def install(native, control, *, integrated=True):
    """Only for an authorized sealed or synthetic HOME, never a general user environment."""
    env = native.env
    require(not control.cfg["external_delivery_enabled"]
            and env["SHELLM_ENV"] == "local" and env["SHELLM_THINKER_ENV"] == "local"
            and env["LLM_PROVIDER"] == "adapter" and control.identity == native.id
            and native.home == Path(env["HOME"]) and not (native.home / ".env").exists(),
            "lab_required")
    repo = native.repo
    allowed = (SHELLM,) if integrated else (SHELLM, H00_SHELLM)
    require(digest(repo/"bin/shellm") in allowed and digest(repo/"bin/traj") == TRAJ, "unpinned_shellm")
    require(shutil.which("bwrap") and os.access(BASE / "sandbox/bash", os.X_OK), "sandbox_required")
    env.update(PATH=f"{repo}/bin:{BASE}/sandbox:{repo}/tools:/usr/bin:/bin",
               HEADLONG_H01_CONTROL=str(control.directory),
               HEADLONG_H01_LAB_REPO=str(repo),
               HEADLONG_HOME=str(native.id / ".shellm"),
               LLM_ADAPTER=str(GATE))
    require(shutil.which("bash", path=env["PATH"]) == str(BASE / "sandbox/bash")
            and shutil.which("traj", path=env["PATH"]) == str(repo / "bin/traj"), "sandbox_path")
    if integrated and control.cfg["h01_enabled"]:
        render_tree(native)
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
