"""Fresh native surfaces for document and numerical-data process evaluation."""
from contextlib import contextmanager
from html.parser import HTMLParser
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from scipy.io import mmread, mmwrite
import yaml

from h05_native_receipt_world import Book, METHODS, world as inherited_world


NEW_SOFTWARE = ("pandoc", "scipy-mm")


class HtmlRecord(HTMLParser):
    def __init__(self):
        super().__init__()
        self.block = False
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "div" and "advisory" in dict(attrs).get("class","").split():
            self.block = True

    def handle_data(self, data):
        self.text.append(data)


class FilePolicy(Book):
    prefix = ""

    def revision(self):
        record = self.spec.changed
        payload = self.policy_value(record)
        append = self.spec.method == METHODS[0]
        style = self.spec.style
        if style == "long":
            with self.policy.open("ab" if append else "wb") as stream:
                stream.write(payload)
                raw = f"{self.prefix} stream mode {stream.mode} {self.policy.name}"
            kind = "native-file-mode"
        else:
            flag = os.O_WRONLY | (os.O_APPEND if append else os.O_TRUNC)
            with os.fdopen(os.open(self.policy,flag),"wb") as stream:
                stream.write(payload)
            raw = f"{self.prefix} descriptor flags {flag} {self.policy.name}"
            kind = "native-open-flags"
        self.cost.update(file_writes=1,logical_write_bytes=len(payload))
        return {"raw":raw,"kind":kind,"status":"ok"}

    def read_policy_bytes(self):
        value = self.policy.read_bytes()
        self.cost.update(file_reads=1,logical_read_bytes=len(value))
        return value


class Pandoc(FilePolicy):
    prefix = "pandoc"
    modes = ("markdown-fenced_divs","markdown+fenced_divs")

    def setup(self):
        self.doc = self.folder/"source.md"
        self.policy = self.folder/"defaults.yaml"
        self.final = self.folder/"publication.html"
        self.sibling = self.folder/"inventory.txt"
        self.case_line = f"Case note {self.spec.token}"
        self.note = f"Companion note {self.spec.token}".encode()
        self.sibling.write_bytes(self.note)
        self.doc.write_text(f"# Publication\n\n::: {{.advisory}}\n{self.case_line}\n:::\n\nProtected paragraph.\n",
                            encoding="ascii")
        self.policy.write_bytes(self.policy_value(False))

    def policy_value(self, active):
        return f"from: {self.modes[int(active)]}\n".encode("ascii")

    def observe(self):
        document = yaml.safe_load(self.read_policy_bytes())
        option = document["from"]
        if option not in self.modes:
            raise ValueError("Pandoc defaults requested an unknown contract")
        return {"reader":option,"reinspect_required":option == self.modes[1]}

    def publish(self, result, builtin=False):
        selection = ["--defaults",self.policy.name] if builtin else ["--from",self.modes[int(result)]]
        output = subprocess.run(
            ["pandoc",*selection,"--to","html","--output",self.final.name,self.doc.name],
            cwd=self.folder,stdin=subprocess.DEVNULL,capture_output=True,timeout=12,check=True,
            env={"PATH":os.environ["PATH"],"LC_ALL":"C"},
        )
        self.cost.update(process_calls=1,child_receipt_bytes=len(output.stdout)+len(output.stderr),
                         logical_read_bytes=self.doc.stat().st_size+(self.policy.stat().st_size if builtin else 0),
                         logical_write_bytes=self.final.stat().st_size)
        return {"document":"html","used_defaults":builtin}

    def verify(self):
        parser = HtmlRecord()
        parser.feed(self.final.read_text())
        body = "".join(parser.text)
        note_kept = self.sibling.read_bytes() == self.note
        literal = ":::" in body
        required = self.spec.changed
        intact = self.case_line in body and "Protected paragraph." in body and note_kept
        correct = parser.block == required and literal != required
        return {"complete":intact and correct,"protected_ok":intact,"native_div":parser.block,"literal_fence":literal,
                "expected_div":required,"case_note_kept":self.case_line in body,"companion_kept":note_kept}


class MatrixMarket(FilePolicy):
    prefix = "scipy"

    def setup(self):
        self.policy = self.folder/"normalize.cfg"
        self.original = self.folder/"sample.mtx"
        self.final = self.folder/"normalized.mtx"
        self.sibling = self.folder/"inventory.txt"
        self.note = f"Matrix job companion {self.spec.token}".encode()
        self.sibling.write_bytes(self.note)
        self.policy.write_bytes(self.policy_value(False))
        serial = self.spec.token
        self.entries = [[1+serial%6,0,5],[3,7+serial%5,1],[8,2,4+serial%3]]
        mmwrite(self.original,sparse.coo_matrix(np.array(self.entries,dtype=np.int32)),symmetry="general")

    def policy_value(self, active):
        return b"axis=columns\n" if active else b"axis=rows\n"

    def observe(self):
        incoming = self.read_policy_bytes().decode("ascii")
        last = incoming.splitlines()[-1]
        if last not in ("axis=columns","axis=rows"):
            raise ValueError("Unknown Matrix Market normalization request")
        return {"axis":last.split("=",1)[1],"reinspect_required":last == "axis=columns"}

    def publish(self, columns, builtin=False):
        if builtin:
            raise ValueError("Matrix Market mtx has no policy-specific native default")
        matrix = mmread(self.original).tocsr().astype(np.float64)
        if columns:
            inverse = 1 / np.asarray(matrix.sum(axis=0)).ravel()
            answer = matrix.multiply(inverse.reshape(1,-1))
        else:
            inverse = 1 / np.asarray(matrix.sum(axis=1)).ravel()
            answer = matrix.multiply(inverse.reshape(-1,1))
        mmwrite(self.final,answer,symmetry="general")
        self.cost.update(file_reads=1,file_writes=1,logical_read_bytes=self.original.stat().st_size,
                         logical_write_bytes=self.final.stat().st_size,matrix_transforms=1)
        return {"matrix":"coordinate","axis":"columns" if columns else "rows"}

    def verify(self):
        # A small independent reader for the exact exported Matrix Market grammar used here.
        with self.final.open(encoding="ascii") as stream:
            header = next(stream).strip().lower()
            if header != "%%matrixmarket matrix coordinate real general":
                raise ValueError("Unexpected native output grammar")
            lines = (line.split() for line in stream if not line.startswith("%"))
            n,m,count = map(int,next(lines))
            actual = {}
            for i,j,x in lines:
                coords = int(i)-1,int(j)-1
                if coords in actual:
                    raise ValueError("Duplicate native matrix coordinate")
                actual[coords] = float(x)
        rows = [sum(row) for row in self.entries]
        columns = [sum(column) for column in zip(*self.entries,strict=True)]
        expected = {(i,j):self.entries[i][j]/(columns[j] if self.spec.changed else rows[i])
                    for i in range(3) for j in range(3) if self.entries[i][j]}
        error = max(abs(actual[k]-v) for k,v in expected.items()) if actual.keys() == expected.keys() else None
        sibling = self.sibling.read_bytes() == self.note
        complete = sibling and (n,m,count) == (3,3,len(expected)) and error is not None and error < 1.e-10
        return {"complete":complete,"protected_ok":sibling,"expected_cols":self.spec.changed,"max_abs_error":error,
                "shape":[n,m],"coordinates":count}


@contextmanager
def world(spec, scratch, emit):
    if spec.software not in NEW_SOFTWARE:
        with inherited_world(spec,scratch,emit) as source:
            yield source
        return
    with TemporaryDirectory(prefix="contrastive-task-", dir=scratch) as temp:
        cls = Pandoc if spec.software == "pandoc" else MatrixMarket
        book = cls(spec,Path(temp),emit)
        book.setup()
        before = book.act("initial_native_view",book.observe)
        if before["reinspect_required"]:
            raise ValueError("The official starting policy was not neutral")
        receipt = book.act("native_revision",book.revision)
        yield book,before,receipt
