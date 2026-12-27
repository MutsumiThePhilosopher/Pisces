"""Host adapter for the immutable, closed H05 numeric stream."""
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import tempfile

from h05_open_learning_cli import CORE, G35, ROOT
from h05_open_learning_core import EVENT_WIDTH,STATE_BYTES,WIDTH
from ps06_particle_belief import digest

sys.path.insert(0,str(G35))
from codec import canonical,decode_arrays,encode_arrays


class Stream:
    def __init__(self,path):
        self.model_path = path
        self.sequence = 0
        self.sent = self.received = 0
        self.opening = self.closing = None

    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory(prefix="h05-closed-stream-")
        folder = Path(self.directory.name)
        for p in (CORE,ROOT/"h05_open_learning_worker.py",G35/"codec.py",G35/"seal.py",self.model_path):
            shutil.copy2(p,folder/p.name)
        env = {"LC_ALL":"C","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        self.process = subprocess.Popen([sys.executable,"-I","-B","-u",str(folder/"h05_open_learning_worker.py"),
                                         str(folder/self.model_path.name),digest(self.model_path)],cwd=folder,env=env,
                                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            self.opening = self._receive()
            if self.opening["stage"]!="sealed" or self.opening["model_sha256"]!=digest(self.model_path):
                raise ValueError("worker not sealed under the inherited model")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def _receive(self):
        import json
        with selectors.DefaultSelector() as monitor:
            monitor.register(self.process.stdout,selectors.EVENT_READ)
            if not monitor.select(timeout=15):
                raise TimeoutError("closed numerical worker did not respond")
        raw=self.process.stdout.readline(65537)
        self.received += len(raw)
        if not raw.endswith(b"\n") or len(raw)>65536:
            raise RuntimeError("invalid or absent closed worker response")
        return json.loads(raw)

    def _write(self,message):
        data=canonical(message)+b"\n"
        self.sent += len(data)
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def operation(self,op,arrays,max_bytes):
        self._write(dict(op=op,seq=self.sequence,numeric=encode_arrays(arrays,max_bytes)))
        answer=self._receive()
        if answer.get("seq")!=self.sequence:
            raise ValueError("closed numerical operation out of order")
        self.sequence+=1
        return answer

    def restore(self,state):
        return self.operation("restore",state,STATE_BYTES)

    def read(self,query):
        return self.operation("read",dict(query=query),WIDTH*4)

    def feedback(self,event):
        answer=self.operation("feedback",dict(event=event),EVENT_WIDTH*4)
        state=decode_arrays(answer["state"],STATE_BYTES)
        return state,answer["state_sha256"]

    def __exit__(self,kind,detail,trace):
        try:
            if kind is None:
                self._write(dict(op="close",seq=self.sequence))
                self.closing=self._receive()
                self.process.wait(timeout=5)
                stderr = self.process.stderr.read()
                if self.process.returncode or stderr or self.closing["violations"]:
                    raise RuntimeError("closed numerical worker did not shut down cleanly")
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
            for pipe in (self.process.stdin,self.process.stdout,self.process.stderr):
                pipe.close()
            self.directory.cleanup()
