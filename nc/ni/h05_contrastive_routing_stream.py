"""Stage only the frozen model and public numerical code, without native receipts."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from h05_open_learning_cli import CORE, G35, ROOT
from h05_contrastive_routing_core import EXTRA_WORK_BYTES
from h05_paired_core import ACTIVE_CAP
from h05_paired_stream import PairedStream
from ps06_particle_belief import digest


class ContrastiveStream(PairedStream):
    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory(prefix="h05-contrastive-route-")
        folder = Path(self.directory.name)
        names = ("h05_open_learning_worker.py", "h05_relative_feedback_core.py", "h05_sparse_revision_core.py",
                 "h05_observed_pair_core.py", "h05_prompt_routing_core.py", "h05_paired_core.py",
                 "h05_contrastive_routing_core.py", "h05_contrastive_routing_worker.py")
        for path in (CORE, *(ROOT / n for n in names), G35 / "codec.py", G35 / "seal.py", self.model_path):
            shutil.copy2(path, folder/path.name)
        sha = digest(self.model_path)
        env = {"LC_ALL":"C","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", str(folder/names[-1]), str(folder/self.model_path.name), sha],
            cwd=folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            self.opening = self._receive()
            if self.opening["stage"] != "sealed" or self.opening["model_sha256"] != sha:
                raise ValueError("Numeric worker failed to seal under the committed model")
            if self.opening["conservative_numeric_bytes"] + EXTRA_WORK_BYTES > ACTIVE_CAP:
                raise ValueError("Projection exceeds the sealed numeric working bound")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
