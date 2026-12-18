"""Operator-owned policy, disjoint from the identity and all generated code."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import uuid

from .codec import Fault, canonical, fields, flag, hashed, name, number, one, parse, require, uid

DEFAULTS = {
    "h01_enabled": False, "context_max_candidates": 6, "context_token_budget": 1200,
    "work_items_per_cycle": 128, "rule_work_limit": 4096, "issue_cooldown_seconds": 300,
    "max_extra_wakes_per_minute": 2, "prediction_late_grace_seconds": 30,
    "epsilon": 1e-6, "model_extraction_enabled": False, "external_delivery_enabled": False,
    "budget_policy": "operator_required_for_live_model", "attention": True,
    "revision": True, "error_candidates": True, "background": True,
    "disk_floor_bytes": 64 * 1024**2, "low_calls": 2, "sample_interval_seconds": 60,
    "identity_scope": "single_user", "max_probe_bytes": 1024 * 1024, "probe_dir": "h01",
    "auto_probes_per_boundary": 2,
}
_BOUNDS = {
    "context_max_candidates": (0, 16), "context_token_budget": (0, 8192),
    "work_items_per_cycle": (1, 2048), "rule_work_limit": (1, 50000),
    "issue_cooldown_seconds": (0, 86400), "max_extra_wakes_per_minute": (0, 6),
    "prediction_late_grace_seconds": (0, 86400), "disk_floor_bytes": (0, 2**50),
    "low_calls": (0, 100000), "sample_interval_seconds": (1, 86400),
    "max_probe_bytes": (1, 8*1024**2),
    "auto_probes_per_boundary": (0, 6),
}


def policy(settings):
    fields(settings, (), DEFAULTS)
    result = {**DEFAULTS, **settings}
    for k, v in result.items():
        if k in _BOUNDS:
            number(v, *_BOUNDS[k], integer=True)
        elif type(DEFAULTS[k]) is bool:
            flag(v)
    number(result["epsilon"], 1e-12, 0.1)
    one(result["identity_scope"], ("single_user", "informed_test"))
    name(result["probe_dir"], 64)
    require(result["budget_policy"] == DEFAULTS["budget_policy"], "budget_policy")
    require(not result["model_extraction_enabled"], "unsupported_policy")
    require(not result["external_delivery_enabled"] or result["identity_scope"] == "single_user",
            "single_user_only")
    return result


def private(path, directory=False):
    s = path.lstat()
    if s.st_uid != os.geteuid() or s.st_mode & 0o077:
        raise Fault("unsafe_control_permissions")
    if not (stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1):
        raise Fault("unsafe_control_file")
    return path


def write_private(path, raw):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())


class Control:
    """Trusted supervisor object. Never serialize or pass to the model process."""

    @classmethod
    def create(cls, directory, identity, root, settings=None):
        directory = Path(directory).absolute()
        identity = Path(identity).resolve(strict=True)
        require(not directory.exists() and directory.resolve() == directory
                and not directory.is_relative_to(identity), "control_location")
        cfg = policy(settings or {})
        directory.mkdir(mode=0o700)
        (directory / "view").mkdir(mode=0o700)
        write_private(directory / "binding.json", canonical(
            {"identity": str(identity), "root": uid(root)}).encode())
        write_private(directory / "settings.json", canonical(cfg).encode())
        write_private(directory / "key", os.urandom(32))
        return cls(directory)

    def __init__(self, path):
        d = Path(path).absolute()
        require(d == d.resolve(strict=True), "control_symlink")
        self.directory = private(d, True)
        binding = fields(parse(private(d / "binding.json").read_bytes()), ("identity", "root"))
        self.root = uid(binding["root"])
        self.identity = Path(binding["identity"])
        require(self.identity == self.identity.resolve(strict=True)
                and not d.is_relative_to(self.identity), "binding")
        self.trajectories = self.identity / "trajectories"
        self.work = self.identity / "workdir"
        self.secret = private(d / "key").read_bytes()
        require(len(self.secret) == 32, "key_size")
        self.cfg = policy(parse(private(d / "settings.json").read_bytes()))
        self.hash = hashed(self.cfg)
        self.view = private(d / "view", True) / "projection.sqlite"

    def configure(self, changes):
        cfg = policy({**self.cfg, **fields(changes, (), DEFAULTS)})
        if self.view.exists():
            require(cfg["revision"] == self.cfg["revision"] and cfg["probe_dir"] == self.cfg["probe_dir"],
                    "new_identity_for_scope_change")
        temp = self.directory / ("settings." + uuid.uuid4().hex)
        write_private(temp, canonical(cfg).encode())
        os.replace(temp, self.directory / "settings.json")
        return Control(self.directory)

    def check_identity(self):
        require(Path(os.environ["IDENTITY_DIR"]).resolve(strict=True) == self.identity
                and os.environ.get("TRAJ_ID") == self.root
                and os.environ.get("ROOT_TRAJ_ID", self.root) == self.root
                and Path(os.environ["TRAJ_DIR"]).resolve(strict=True) == self.trajectories,
                "wrong_identity")
