"""Report whether the current host can start the offline network namespace."""
import json
import shutil
import subprocess
import sys


def probe():
    executable = shutil.which("bwrap")
    if executable is None:
        return {"ready": False, "reason": "bubblewrap_not_found"}
    try:
        # One inert command, read-only mount, no model, and no relaxed network arm.
        result = subprocess.run(
            [executable, "--unshare-user", "--unshare-net", "--ro-bind", "/", "/",
             "--", "/bin/true"],
            env={"PATH": "/usr/bin:/bin", "LANG": "C"}, capture_output=True, text=True,
            timeout=5, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ready": False, "reason": "bubblewrap_timed_out"}
    except OSError as error:
        return {"ready": False, "reason": "bubblewrap_not_executable", "errno": error.errno}
    if result.returncode == 0:
        return {"ready": True, "reason": "namespace_smoke_only"}
    reason = ("network_namespace_unavailable" if "NETLINK_ROUTE" in result.stderr
              else "bubblewrap_failed")
    return {"ready": False, "reason": reason, "exit": result.returncode}


if __name__ == "__main__":
    status = probe()
    print(json.dumps(status))
    sys.exit(0 if status["ready"] else 2)
