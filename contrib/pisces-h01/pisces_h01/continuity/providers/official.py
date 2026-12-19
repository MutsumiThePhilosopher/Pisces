"""Pinned launcher inside the dedicated, operator-restricted sign-in service.

This deliberately has no general command, proxy, HOME or RPC argument. A
working credential does not authorize a turn. Production service selection
remains disabled on the pinned build until a signed-in preflight can prove
the session tool policy AND bound rollout retention.
"""
import asyncio
import hashlib
import os
from pathlib import Path
import pwd
import runpy
import tempfile
import time

from ...codec import require
from .app_policy import FLAGS
from .app_rpc import MAX_FRAME


class Official:
    external=True

    def __init__(self, grant):
        require(os.geteuid()!=0 and pwd.getpwuid(os.geteuid()).pw_name=="ph01-codex"
                and os.environ.get("CREDENTIALS_DIRECTORY"),"sign_in_service")
        base=Path(__file__).resolve().parents[3]
        api=runpy.run_path(str(base/"admin/headlong-h01-chatgpt"))
        binary=api["CLI"]
        for path in (binary,api["SELF"],base/"deploy/chatgpt-probe"):
            api["root_owned"](path)
        with binary.open("rb") as stream:
            require(hashlib.file_digest(stream,"sha256").hexdigest()==api["CHECKSUM"],"binary")
        self.profile=grant.backends["codex"]
        self.fingerprint=grant.fingerprint
        self.end=time.monotonic()+min(grant.duration_ms,self.profile.checkpoint_seconds*1000 or
                                      grant.duration_ms)/1000
        self.work=tempfile.TemporaryDirectory(dir="/tmp")
        self.cwd=self.work.name
        self.api=api

    def approved(self, grant):
        return (grant.fingerprint==self.fingerprint and grant.purpose=="synthetic"
                and grant.mode=="active" and time.monotonic()<self.end
                and self.profile.mode=="codex_ephemeral")

    async def start(self, flags, limit):
        require(flags==FLAGS and limit==MAX_FRAME and self.profile.mode=="codex_ephemeral"
                and time.monotonic()<self.end, "rollout_not_certified")
        env=self.api["client_env"]("status",True)
        require(self.api["status"](env),"no_official_login")
        return await asyncio.create_subprocess_exec(
            self.api["CLI"],*FLAGS,"--log-dir",self.cwd,env=env,cwd=self.cwd,close_fds=True,
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,limit=MAX_FRAME)

    async def close(self):
        self.work.cleanup()
