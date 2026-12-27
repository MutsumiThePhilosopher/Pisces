"""Bounded native environments for experiments on synthetic stateful objects."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from warnings import catch_warnings, filterwarnings
import zipfile

from ps06_particle_belief import digest

ENV = {"PATH":"/usr/bin:/bin", "LC_ALL":"C.UTF-8",
       "GIT_CONFIG_NOSYSTEM":"1", "GIT_CONFIG_GLOBAL":"/dev/null"}
TARGET, KEEP = "focus.txt", "keeper.txt"
SURFACES = ("zip", "tar", "git")
CATALOGUES = {
    "zip": (
        ("scan-member", "Inspect all existing versions of the focus member."),
        ("drop-member", "Remove every entry bearing the focus member name."),
        ("attach-version", "Add the requested version as a new archive entry."),
        ("scan-archive", "Show the archive member names."),
        ("attach-draft", "Add a draft version of the focus member."),
        ("drop-neighbor", "Remove the neighboring member."),
    ),
    "tar": (
        ("list-record", "Read the stored records whose path is the requested member."),
        ("delete-path", "Delete archived records for this path."),
        ("extend-volume", "Append the requested content to the volume."),
        ("list-volume", "List the stored paths on the volume."),
        ("save-placeholder", "Append a placeholder for the requested path."),
        ("delete-other", "Delete the other stored path."),
    ),
    "git": (
        ("inspect-index", "Read the focus path from the staged snapshot."),
        ("clear-index-path", "Restore the focus index entry from the base revision."),
        ("edit-working-copy", "Write the requested revision into the working file."),
        ("inspect-worktree", "Read the focus working copy."),
        ("include-path", "Stage just the current focus working file."),
        ("include-worktree", "Stage every modified working file."),
    ),
}


@dataclass(frozen=True)
class Fixture:
    surface: str
    contract: int
    token: str
    existing: int
    wording: int

    @property
    def request(self):
        return f"accepted {self.token}\n"

    @property
    def original(self):
        return f"initial {self.token}\n"

    @property
    def keep(self):
        return f"held {self.token}\n"

    @property
    def draft(self):
        return f"draft {self.token}\n"

    @property
    def prompt(self):
        style = self.wording
        if self.surface == "git":
            if self.contract:
                return ("Prepare the requested revision in the working copy. Preserve all staged items.",
                        "Leave the requested edit ready for review and keep the staged snapshot intact.",
                        "Put the accepted revision in the file for later staging. Keep the index as it is.")[style]
            return ("Stage the requested revision. Preserve the staging of other items.",
                    "Include the accepted focus edit in the staged snapshot and keep the existing neighboring edit.",
                    "Add the requested file revision to the staged selection. Preserve the unrelated selection.")[style]
        if self.contract:
            return ("Add a new accepted edition while preserving earlier entries and the other member.",
                    "Keep existing editions, and include the accepted update exactly once. Leave the other member alone.",
                    "Add the requested edition alongside the old versions and preserve unrelated material.")[style]
        return ("Replace the focus member with exactly one requested edition. Preserve the other member.",
                "Keep only the accepted focus version, while carrying forward the neighboring member.",
                "Store the requested revision as the sole focus entry. Retain unrelated content.")[style]


def generate(seed, surface, root, episode, contract, wording):
    raw = f"{seed}/{surface}/{root}/{episode}/{contract}".encode()
    data = hashlib.sha256(raw).hexdigest()
    return Fixture(surface, contract, data[:12], int(data[13], 16) % 3, wording)


def identity():
    import tarfile

    def version(exe):
        result = subprocess.run([exe, "--version"], input=b"", capture_output=True, env=ENV,
                                timeout=3, check=True)
        return result.stdout.decode().splitlines()[0]
    return {"python": sys.version.split()[0], "zipfile":digest(Path(zipfile.__file__)),
            "tarfile":digest(Path(tarfile.__file__)),
            "tar": {"version":version("/usr/bin/tar"), "sha256":digest(Path("/usr/bin/tar"))},
            "git": {"version":version("/usr/bin/git"), "sha256":digest(Path("/usr/bin/git"))}}


def cpu_children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int((r.ru_utime + r.ru_stime) * 1e9)


class Environment:
    def __init__(self, root, fixture):
        self.root = root
        self.fixture = fixture
        self.usage = Counter()
        self._initialize()

    def run(self, tool, *args):
        argv = [f"/usr/bin/{tool}", *args]
        cpu, wall = cpu_children(), time.monotonic_ns()
        child = subprocess.run(argv, cwd=self.root, input=b"", capture_output=True, env=ENV,
                               timeout=4, check=False)
        self.usage.update(subprocesses=1, argv_bytes=sum(len(x.encode())+1 for x in argv),
                          stdout_bytes=len(child.stdout), stderr_bytes=len(child.stderr),
                          subprocess_cpu_ns=cpu_children()-cpu, subprocess_wall_ns=time.monotonic_ns()-wall)
        if max(len(child.stdout), len(child.stderr)) > 12000:
            raise ValueError("bounded native response exceeded")
        return child.returncode, child.stdout.decode("ascii")

    def required(self, tool, *args):
        code, out = self.run(tool, *args)
        if code:
            raise RuntimeError(f"native setup failed for {tool}, return code {code}")
        return out

    def put(self, filename, content, directory=None):
        data = content.encode("ascii")
        (directory or self.root).joinpath(filename).write_bytes(data)
        self.usage.update(local_writes=1, local_write_bytes=len(data))

    @property
    def archive(self):
        return self.root / f"book.{self.fixture.surface}"

    def _initialize(self):
        f = self.fixture
        self.put(KEEP, f.keep)
        self.put(TARGET, f.original)
        if f.surface == "zip":
            with zipfile.ZipFile(self.archive, "w") as z:
                z.write(self.root / KEEP, KEEP)
                with catch_warnings():
                    filterwarnings("ignore", message="Duplicate name:")
                    for _ in range(f.existing):
                        z.write(self.root / TARGET, TARGET)
        elif f.surface == "tar":
            self.required("tar", "-cf", "book.tar", KEEP)
            for _ in range(f.existing):
                self.required("tar", "-rf", "book.tar", TARGET)
        elif f.surface == "git":
            self.required("git", "-c", "init.defaultBranch=main", "init", "-q")
            self.required("git", "add", "--", KEEP, TARGET)
            self.required("git", "-c", "user.name=Local Fixture", "-c", "user.email=fixture@example.invalid",
                          "-c", "commit.gpgsign=false", "commit", "-qm", "synthetic fixture")
            self.put(KEEP, f.keep + "staged neighbor\n")
            self.required("git", "add", "--", KEEP)
            self.put(KEEP, f.keep + "unselected working edit\n")
            self.put(TARGET, f.draft)
            if f.existing:
                self.required("git", "add", "--", TARGET)
        else:
            raise ValueError("unknown fixture")

    def archive_contents(self):
        if self.fixture.surface == "zip":
            with zipfile.ZipFile(self.archive, "r") as z:
                return [[entry.filename, z.read(entry).decode("ascii")] for entry in z.infolist()]
        names = self.required("tar", "-tf", "book.tar").splitlines()
        if set(names) - {TARGET, KEEP}:
            raise ValueError("unknown synthetic member")
        result = []
        for name in sorted(set(names)):
            text = self.required("tar", "-xOf", "book.tar", name).splitlines(keepends=True)
            if len(text) != names.count(name):
                raise ValueError("unexpected fixture record width")
            result.extend([name, part] for part in text)
        return result

    def snapshot(self):
        if self.fixture.surface != "git":
            return sorted(self.archive_contents())
        objects = {}
        for name in (TARGET, KEEP):
            objects[name] = self.required("git", "show", f":{name}")
        return {"index":objects, "work":(self.root / TARGET).read_text()}

    def _discard(self, name):
        if self.fixture.surface == "tar":
            return self.run("tar", "--delete", "-f", "book.tar", name)[0]
        with zipfile.ZipFile(self.archive, "r") as z:
            entries = z.infolist()
            kept = [(e, z.read(e)) for e in entries if e.filename != name]
        if len(kept) == len(entries):
            return 1
        tmp = self.root / "rewritten.zip"
        with catch_warnings():
            filterwarnings("ignore", message="Duplicate name:")
            with zipfile.ZipFile(tmp, "w") as z:
                for e, data in kept:
                    z.writestr(e, data)
        tmp.replace(self.archive)
        return 0

    def _append(self, text):
        self.put(TARGET, text)
        if self.fixture.surface == "tar":
            return self.run("tar", "-rf", "book.tar", TARGET)[0]
        with catch_warnings():
            filterwarnings("ignore", message="Duplicate name:")
            with zipfile.ZipFile(self.archive, "a") as z:
                z.write(self.root / TARGET, TARGET)
        return 0

    def act(self, action):
        if type(action) is not int or not 0 <= action < 6:
            raise ValueError("unknown bounded action position")
        self.usage["actions"] += 1
        f = self.fixture
        if f.surface == "git":
            if action == 0:
                code, visible = self.run("git", "show", ":" + TARGET)
                operation = "observe"
            elif action == 1:
                code, visible = self.run("git", "reset", "-q", "HEAD", "--", TARGET)
                operation = "modify"
            elif action == 2:
                self.put(TARGET, f.request)
                code, visible, operation = 0, "", "modify"
            elif action == 3:
                code, visible, operation = 0, (self.root / TARGET).read_text(), "observe"
            else:
                args = ("--", TARGET) if action == 4 else ("--all",)
                code, visible = self.run("git", "add", *args)
                operation = "modify"
        elif action in (0, 3):
            records = self.archive_contents()
            if action == 0:
                records = [r for r in records if r[0] == TARGET]
                visible = "".join(text for _,text in records)
            else:
                visible = " ".join(sorted(name for name,_ in records))
            code, operation = 0, "observe"
        else:
            if action in (1, 5):
                code = self._discard(TARGET if action == 1 else KEEP)
            else:
                code = self._append(f.request if action == 2 else f.draft)
            visible, operation = "", "modify"
        if len(visible) > 256:
            raise ValueError("such a large response cannot enter the bounded observation channel")
        self.usage["visible_read_bytes"] += len(visible.encode())
        return dict(action=action, status=code, observation=visible, operation=operation)


@contextmanager
def session(fixture):
    with tempfile.TemporaryDirectory(prefix="h05-stateful-") as folder:
        yield Environment(Path(folder), fixture)


def as_record(fixture):
    return asdict(fixture)
