"""Owner-held lab worker private stdio. No socket exposed to model/sandbox."""
import asyncio, json, os, pathlib, select, subprocess, sys, time, threading
import pyte, pexpect, wcwidth, ptyprocess
class Client:
    def __init__(self,directory,apps):
        self.root=pathlib.Path(directory).resolve()
        os.chmod(self.root,0o700)
        self.cfg=self.root/"device-config.json"
        self.cfg.write_text(json.dumps({"directory":str(self.root),"apps":[{"label":a.label,"argv":a.argv} for a in apps]}))
        os.chmod(self.cfg,0o600)
        self.proc=None;self.lock=threading.Lock();self.poisoned=False;self.buf=b""
    async def __aenter__(self):
        worker=pathlib.Path(__file__).with_name("device_worker.py")
        deps=os.pathsep.join(sorted({str(pathlib.Path(m.__file__).parent.parent) for m in (pyte,pexpect,wcwidth,ptyprocess)}))
        env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":str(self.root),"LANG":"C.UTF-8","PYTHONPATH":deps}
        with open(self.root/"device-stderr.log","wb") as err:
            self.proc=subprocess.Popen([sys.executable,str(worker),str(self.cfg)],stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,stderr=err,env=env,bufsize=0)
        try:
            ready=await asyncio.to_thread(self._read,4)
            if ready!={"ready":True}:raise RuntimeError("worker_startup")
            return self
        except BaseException:
            self.poisoned=True
            await self.__aexit__(None,None,None)
            raise
    async def __aexit__(self,*_):
        if self.proc and self.proc.poll() is None:
            if not self.poisoned:
                try:await asyncio.to_thread(self._rpc,"shutdown")
                except Exception:pass
            try:self.proc.stdin.close()
            except OSError:pass
            try:await asyncio.to_thread(self.proc.wait,3)
            except subprocess.TimeoutExpired:
                self.proc.kill();await asyncio.to_thread(self.proc.wait)
        if self.proc:
            for f in (self.proc.stdin,self.proc.stdout):
                if f and not f.closed:f.close()
    def _read(self,timeout):
        deadline=time.monotonic()+timeout
        while b"\n" not in self.buf:
            remain=deadline-time.monotonic()
            if remain<=0 or not select.select([self.proc.stdout],[],[],remain)[0]:
                raise RuntimeError("worker_reply_timeout")
            data=os.read(self.proc.stdout.fileno(),65536)
            if not data:raise RuntimeError("worker_reply_unknown")
            self.buf+=data
            if len(self.buf)>1048576:raise RuntimeError("worker_reply_limit")
        line,self.buf=self.buf.split(b"\n",1)
        return json.loads(line)
    def _rpc(self,method,*,before_send=None,**kwargs):
        data=json.dumps({"method":method,**kwargs},ensure_ascii=False).encode()+b"\n"
        if len(data)>16384:raise ValueError("request_too_large")
        with self.lock:
            if self.poisoned: raise RuntimeError("worker_transport_poisoned")
            if before_send is not None:
                before_send()
            try:
                remaining=memoryview(data)
                while remaining:
                    written=self.proc.stdin.write(remaining)
                    if not written:raise RuntimeError("worker_write_unknown")
                    remaining=remaining[written:]
                self.proc.stdin.flush()
                reply=self._read(2)
                if "unknown" in reply:raise RuntimeError("worker_reply_unknown")
            except Exception:
                self.poisoned=True;raise
        if "refused" in reply:raise ValueError("worker_refused")
        return reply["result"]
    def observe(self,since=None):return self._rpc("observe",since=since)
    def open(self, name, *, generation=None, focus_epoch=None, before_send=None):
        return self._rpc("open", name=name, generation=generation, focus_epoch=focus_epoch,
                         before_send=before_send)

    def switch(self, window, *, generation=None, focus_epoch=None, before_send=None):
        return self._rpc("switch", window=window, generation=generation, focus_epoch=focus_epoch,
                         before_send=before_send)

    def close_window(self, window, *, generation=None, focus_epoch=None, before_send=None):
        return self._rpc("close_window", window=window, generation=generation, focus_epoch=focus_epoch,
                         before_send=before_send)
    def input(self,**kwargs):return self._rpc("input",**kwargs)
