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
SHELLM = "7499f7590219a2c438a2b07663e3aedb3c45ec705c96b861e300b8ad9879dbb9"
BRIEF_STEP = "8763b8e29a03499a59e400e822e586df9a44d53191ab9cbe72ad23c999d70178"
STEP = "13e512f0546bbf1618810bc4306fed319df4a6eee934306478a7685a84729387"
MIXED_STEP = "9e7cd255e522708b3893af33cfc23f2dac48d8fc399e199066d2636a2fe51f78"
PREVIOUS_STEP = "aa46728b37c1c9e48fbab46a6b8a54667b7aa88b39ab1f3b27a75c2b3b0c5547"
STOCK_PROMPT = "9b1e442b9465aacbf2a34a5a82ad8bd04bf38db25bf241002ebe01fee947d070"
H00_CHAT = "09b1f84757920004085c17112758545fef89ddb2a949fdb11027ef3e1fca1de3"
CHAT = "b6cb26fa616895165d764bb69f45676bd98eb7316e111c53790097a2b67842a8"
H00_TRAJ = "12238438649a140c6a6a7c3ee354b4282cd481a925a3048aef1fd860355d2298"
TRAJ = "aa20b7d6dfdd0536216907dd98d03f4bdd8c90ce7028f8105a1fd708ac5c410b"
STOCK_COMMON = "d42bc68eba9018cdf8c0c9d2de3c0cb0dff77d9bf1459478ce187b25d05dc60a"
BRIEF_COMMON = "809a83a886d9aabdf5d875ff7bd534cb5f82381c7e63b8c5edea31bc26d8ab89"
COMMON = "749eaac318363bfa5796ba3e852fe4279dfc1314802696df5048ea8565f852c0"
CONTEXT = "51f424d31e93eda472420c3953901da34d8a84d24727db7f58130ab30ad4cb75"


PREVIOUS_RESPONDER = "a075f6a34ce7ba1e16fcf28d6edd3c2ccedae8fb0ffb95149a4387f33e13dad3"
BRIEF_RESPONDER = "3f1d3a80ed07f880eb1e3c44286173ac2ade9049a3a2855c8bd79b1b9a79badc"
RESPONDER = "c52bbbba89306a9e665275564c35d6ee0732462c22e7672c2d3c29e568c1990a"

DISPATCHER = "261d851d28aafed0658bc905ae98069500437c14fbd2ae5625586d1be2dcf135"

RECAP = "684b63a2e6be9352845739a3e383771f7c2c2ab2e7d748cdbd7195a03f36c94e"

OVERLAY = "c48298db5e537a9975ba8a494f49f51859379e217cac9dc07dd926abc8a4b91f"

SKILLS = "3bb13894dc2b303702853c793c44500b5c162bb9009bb73f31d71cc7a2c01941"
MEM = "22cf431f93eb0b755ee998515e643996c65606875ad268549a50738d3479d33a"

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
    require(digest(source/"monolith/step") in (STEP, BRIEF_STEP, MIXED_STEP, PREVIOUS_STEP, V1_STEP, M3_STEP)
            and digest(source/"monolith/prompt.md") == STOCK_PROMPT
            and not (source/"monolith/shellm.md").exists(), "custom_thinker_review")
    step = native.repo/"thinkers/monolith/step"
    require(digest(step) == STEP, "unreviewed_step")
    common = native.repo/"thinkers/_lib/common.sh"
    require(digest(source/"_lib/common.sh") in (STOCK_COMMON, BRIEF_COMMON, COMMON, V1_COMMON) and
            digest(common) == COMMON and digest(native.repo/"bin/context") == CONTEXT
            and digest(native.repo/"bin/mem")==MEM and digest(native.repo/"bin/skills")==SKILLS,
            "unreviewed_context")
    responder = native.repo/"thinkers/responder/step"
    require(digest(source/"responder/step") in (RESPONDER, BRIEF_RESPONDER, PREVIOUS_RESPONDER, V1_RESPONDER, M3_RESPONDER, M6_RESPONDER) and
            digest(responder) == RESPONDER and digest(native.repo/"bin/thinkers") == DISPATCHER
            and digest(native.repo/"bin/recap") == RECAP,
            "unreviewed_responder")
    overlay = Path(tempfile.mkdtemp(dir=native.home/"tmp", prefix="run-"))/"thinkers"
    shutil.copytree(source, overlay)
    shutil.copy2(step, overlay/"monolith/step")
    shutil.copy2(responder, overlay/"responder/step")
    shutil.copy2(common, overlay/"_lib/common.sh")
    lib = BASE/"thinkers/h01.sh"
    require(digest(lib)==OVERLAY and not (overlay/"_lib/h01.sh").exists(), "unreviewed_overlay")
    shutil.copy2(lib, overlay/"_lib/h01.sh")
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
    allowed_traj = (TRAJ,) if integrated else (TRAJ, H00_TRAJ)
    require(digest(repo/"bin/chat") in ((CHAT,) if integrated else (CHAT,H00_CHAT)), "unpinned_chat")
    require(digest(repo/"bin/shellm") in allowed and digest(repo/"bin/traj") in allowed_traj, "unpinned_shellm")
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
