"""Launch the small sealed comparative worker without changing prior artifacts."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from h05_open_learning_cli import CORE,G35,ROOT
from h05_open_learning_core import STATE_BYTES,WIDTH
from h05_open_learning_stream import Stream,decode_arrays
from ps06_particle_belief import digest


class RelativeStream(Stream):
    def __init__(self,path,algorithm):
        super().__init__(path)
        self.algorithm=algorithm

    def __enter__(self):
        self.directory=tempfile.TemporaryDirectory(prefix="h05-relative-stream-")
        folder=Path(self.directory.name)
        files=(CORE,ROOT/"h05_open_learning_worker.py",ROOT/"h05_relative_feedback_core.py",
               ROOT/"h05_relative_feedback_worker.py",G35/"codec.py",G35/"seal.py",self.model_path)
        for p in files:
            shutil.copy2(p,folder/p.name)
        env={"LC_ALL":"C","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        self.process=subprocess.Popen([sys.executable,"-I","-B","-u",str(folder/"h05_relative_feedback_worker.py"),
                                      str(folder/self.model_path.name),digest(self.model_path),self.algorithm],cwd=folder,env=env,
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            self.opening=self._receive()
            if self.opening["stage"]!="sealed" or self.opening["model_sha256"]!=digest(self.model_path):
                raise ValueError("comparative worker state was not sealed")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def feedback_slate(self,slate):
        output=self.operation("feedback",dict(event=slate),WIDTH*4)
        return decode_arrays(output["state"],STATE_BYTES),output["state_sha256"]
