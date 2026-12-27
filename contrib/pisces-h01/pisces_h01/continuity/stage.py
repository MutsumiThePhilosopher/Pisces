"""Per-job private copy, never bind the writable identity into managed execution.

The files below are *material*, not executable configuration for the supervisor.
Only bounded regular files can be published. Deletion, links, mode changes and
writes into a concurrent notes transaction are outside this grant.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from errno import ENOSPC
import hashlib
import os
from pathlib import Path
import stat
from tempfile import mkstemp

from ..adapter import plain_file
from ..codec import Rejected, fields, hashed, public_data, require
from ..config import write_private
from .journal import digest, sync

FOLDERS = ("workdir", "memories", "skills")
FILE_SIZE = 8*1024**2
MAX_TOTAL = 48*1024**2
COUNT = 4096


def content(path):
    with plain_file(path) as f:
        size = os.fstat(f.fileno()).st_size
        require(size <= FILE_SIZE, "stage_size")
        # Size the buffer from the open file and read one extra byte to detect growth.
        raw = f.read(size + 1)
    require(len(raw) == size, "file_readset_changed")
    return raw


def stamp(raw):
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def prepared_file(parent, raw):
    path = None
    try:
        try:
            fd, name = mkstemp(prefix=".pending-", dir=parent)
            path = Path(name)
            with os.fdopen(fd, "wb") as file:
                file.write(raw)
                file.flush()
                os.fsync(file.fileno())
        except OSError as error:
            # This temporary file has no published path yet.
            if error.errno == ENOSPC:
                raise Rejected("storage_exhausted") from error
            raise
        yield path
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def inventory(root, repo, *, copy=None, prepared=False, folders=FOLDERS):
    tree, size = {}, 0
    for folder in folders:
        here = root/folder
        require(here.resolve(strict=True)==here and here.is_dir(), "stage_root")
        if copy and prepared:
            target=copy/folder
            require(target.resolve(strict=True)==target and target.is_dir()
                    and not any(target.iterdir()),"stage_not_pristine")
        elif copy:
            (copy/folder).mkdir(mode=0o700)
        stack = [here]
        while stack:
            for path in stack.pop().iterdir():
                key = path.relative_to(root)
                st = path.lstat()
                require(len(tree)<COUNT and len(os.fsencode(key)) <= 640 and len(key.parts)<20,
                        "stage_entries")
                require(all(s.isprintable() for s in key.parts), "stage_name")
                if folder == "memories" and key.parts[1]==".person-notes.lock":
                    continue
                if stat.S_ISLNK(st.st_mode):
                    # Only identity-new's exact skill links. Never traverse a link when copying.
                    target = path.readlink()
                    require(folder == "skills" and len(key.parts)==2 and
                            target == repo/"skills"/path.name, "stage_link")
                    tree[key] = "link:"+stamp(os.fsencode(target))
                    if copy:
                        (copy/key).symlink_to(target)
                elif stat.S_ISDIR(st.st_mode):
                    stack.append(path)
                    tree[key] = "directory"
                    if copy:
                        (copy/key).mkdir(mode=0o700)
                else:
                    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "stage_type")
                    data = content(path)
                    size += len(data)
                    require(size <= MAX_TOTAL, "stage_quota")
                    tree[key] = stamp(data)
                    if copy:
                        write_private(copy/key, data)
    return tree


@dataclass
class Plan:
    key: Path
    before: str | None
    after: str

    def receipt(self):
        return dict(path=stamp(os.fsencode(self.key)), before=self.before, after=self.after)


def verified_publication(action):
    """Project a closed Broker publication without reading any current file."""
    plans = action.get("published")
    effects = action.get("effects")
    if (action.get("state") != "finished" or action.get("capability") != "staged_local"
            or action.get("rc") != 0 or action.get("attempts") != 1 or action.get("started") is None
            or action.get("pending") or action.get("partial") or not action.get("result")
            or type(plans) is not list or not 1 <= len(plans) <= 128 or type(effects) is not list):
        return None
    paths = set()
    directories = 0
    try:
        for plan in plans:
            fields(plan, ("path", "before", "after"))
            path = digest(plan["path"])
            require(path not in paths and plan["before"] != plan["after"], "publication_plan")
            paths.add(path)
            if plan["before"] is not None:
                digest(plan["before"])
            if plan["after"] == "directory":
                require(plan["before"] is None, "publication_directory")
                directories += 1
            else:
                digest(plan["after"])
        effect, = (effect for effect in effects if effect["operation"] == "publish")
        if effect["intent"] != effect["receipt"] or effect["receipt"] != hashed(plans):
            return None
    except (Rejected, KeyError, ValueError, TypeError):
        return None
    return dict(kind="verified_broker_publication", files=len(paths)-directories, directories=directories)


def committed_file_count(action):
    """Count files from a closed staged action, including a verified zero."""
    if (action.get("state") != "finished" or action.get("capability") != "staged_local"
            or action.get("rc") != 0 or action.get("attempts") != 1 or action.get("started") is None
            or not action.get("result") or action.get("pending") or action.get("partial")):
        return None
    publication = verified_publication(action)
    if publication:
        return publication["files"]
    has_publish = any(effect["operation"] == "publish" for effect in action.get("effects", ()))
    return None if action.get("published") or has_publish else 0


def storage_refused(action):
    """A native preparation refusal, with no visible or unresolved effect."""
    return (action.get("reason") == "storage_exhausted" and action.get("state") == "cancelled"
            and action.get("capability") == "staged_local" and action.get("rc") == 0
            and action.get("attempts") == 1 and action.get("started") is not None
            and action.get("pending") is None and not action.get("partial")
            and action.get("effects") == [] and not action.get("published"))


class Stage:
    def __init__(self, control, repo, path, *, prepared=False):
        self.c, self.repo, self.root = control, repo, path
        self.start = inventory(control.identity, repo, copy=path, prepared=prepared)

    def compare(self):
        end = inventory(self.root, self.repo)
        require(self.start.keys() <= end.keys(), "deletion_denied")
        work = []
        for key, current in end.items():
            prior = self.start.get(key)
            if prior == current:
                continue
            require(not current.startswith("link:") and not any(p.startswith(".") and
                    p not in (".gitignore",) for p in key.parts), "protected_name")
            require((prior is None or (len(prior)==64 and len(current)==64)) and
                    not (key.parts[0]=="memories" and "_person-" in key.name), "protected_file")
            if current != "directory":
                data = content(self.root/key)
                # The CLI, mem and files remain data. The broker never executes them.
                public_data(data.decode("utf-8", "replace"))
            work.append(Plan(key, prior, current))
        require(len(work)<=128, "changes_limit")
        return sorted(work, key=lambda x:(len(x.key.parts), x.key))

    def validate(self, changes):
        if not changes:
            return
        current = inventory(self.c.identity, self.repo)
        for plan in changes:
            require(plan.before == current.get(plan.key), "file_conflict")
        # Arbitrary Bash can read all these directories, including names not disclosed in
        # its output. Treat the whole initial mount as the file read set for publication.
        require(current == self.start, "file_readset_changed")

    def publish(self, plan, fence, *, lock=None):
        dest = self.c.identity/plan.key
        require(dest.parent.resolve(strict=True)==dest.parent, "parent_conflict")
        guard = lock if lock is not None else nullcontext()
        if plan.after == "directory":
            with guard:
                fence()
                dest.mkdir(mode=0o700)
        else:
            raw = content(self.root/plan.key)
            require(stamp(raw)==plan.after, "stage_changed")
            with prepared_file(dest.parent, raw) as tmp:
                if plan.before is None:
                    require(not os.path.lexists(dest), "create_conflict")
                    with guard:
                        fence()
                        os.link(tmp, dest, follow_symlinks=False)
                else:
                    require(stamp(content(dest))==plan.before, "file_conflict")
                    with guard:
                        fence()
                        os.replace(tmp, dest)
        sync(dest.parent)
        return plan.receipt()
