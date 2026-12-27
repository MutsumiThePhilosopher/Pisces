"""Stage only the fixed numerical worker, its dependencies and frozen weights."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from h05_open_learning_cli import CORE,G35,ROOT
from h05_relative_feedback_stream import RelativeStream
from ps06_particle_belief import digest


class PairedStream(RelativeStream):
    def __enter__(self):
        self.directory=tempfile.TemporaryDirectory(prefix="h05-paired-bank-")
        folder=Path(self.directory.name)
        source=("h05_open_learning_worker.py","h05_relative_feedback_core.py","h05_sparse_revision_core.py",
                "h05_observed_pair_core.py","h05_prompt_routing_core.py","h05_paired_core.py","h05_paired_worker.py")
        files=(CORE,*(ROOT/n for n in source),G35/"codec.py",G35/"seal.py",self.model_path)
        for path in files:
            shutil.copy2(path,folder/path.name)
        env={"LC_ALL":"C","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        sha=digest(self.model_path)
        self.process=subprocess.Popen([sys.executable,"-I","-B","-u",str(folder/"h05_paired_worker.py"),
                                       str(folder/self.model_path.name),sha],cwd=folder,env=env,
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            self.opening=self._receive()
            if self.opening["stage"]!="sealed" or self.opening["model_sha256"]!=sha:
                raise ValueError("co-observation worker did not seal")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
