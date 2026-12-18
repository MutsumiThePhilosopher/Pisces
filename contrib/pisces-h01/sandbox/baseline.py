"""Two exact commit identities for one immutable H00 Git tree."""
import os
import subprocess

UPSTREAM = "5948e8eb9f56a50a0db58ffb427a06090552fd47"
SNAPSHOT = "1bec519005db0d7c61d1dd8efb9ce545e79df8eb"
TREE = "3912e83fb625f68e16b09b8b9a82ebc61504fdec"


def resolve(repo):
    """Allow only verified ancestry, no replacements, arbitrary tags or floating main."""
    env = dict(os.environ, GIT_NO_REPLACE_OBJECTS="1")
    for sha in (UPSTREAM, SNAPSHOT):
        cmd = ["git", "-C", str(repo)]
        ancestor = subprocess.run(cmd + ["merge-base", "--is-ancestor", sha, "HEAD"],
                                  env=env, capture_output=True)
        if ancestor.returncode:
            continue
        tree = subprocess.check_output(cmd + ["rev-parse", sha + "^{tree}"], env=env, text=True).strip()
        if tree == TREE:
            return sha
    raise ValueError("the verified H00 tree is missing; use a full checkout")
