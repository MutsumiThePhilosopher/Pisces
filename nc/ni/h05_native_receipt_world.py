"""Two actual file-oriented software workflows for native receipt alignment."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import fcntl
import json
import os
import shlex
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator, ValidationError
import yaml

from h05_read_value_native import digest_bytes, json_line


METHODS = ("incremental", "replacement")
TARGETS = ("tar", "yaml-schema")


def file_identity(path):
    return digest_bytes(path.read_bytes())


@dataclass(frozen=True)
class Fixture:
    software: str
    token: int
    method: str
    changed: bool
    style: str


class Book:
    def __init__(self, fixture, folder, emit):
        self.spec = fixture
        self.folder = folder
        self.emit = emit
        self.operations = []
        self.cost = Counter()

    def act(self, name, execute):
        number = len(self.operations)
        proof = self.emit(name, number)
        result = execute()
        self.operations.append({"op": name, "index": number, "proof": proof, "receipt": result})
        self.cost.update(calls=1, visible_bytes=len(json_line(result).encode()))
        return result

    def write(self, name, content):
        (self.folder/name).write_bytes(content)
        self.cost.update(file_writes=1, logical_write_bytes=len(content))


class Archive(Book):
    def setup(self):
        self.result = "artifact.dat"
        self.companion = "protected.dat"
        self.pack = "bundle.tar"
        self.original = f"original {self.spec.token}\n".encode()
        self.wanted = f"replacement payload {self.spec.token}\n".encode()
        self.sibling = f"archive companion {self.spec.token}\n".encode()
        (self.folder/self.result).write_bytes(self.original)
        (self.folder/self.companion).write_bytes(self.sibling)
        self.invoke("--create", [self.result], account=False)

    def invoke(self, verb, members=(), account=True):
        options = ["/usr/bin/tar", verb, "--file", self.pack]
        if verb in ("--append", "--create", "-r", "-c"):
            options.extend(("--format=ustar", "--mtime=@0", "--owner=0", "--group=0"))
        response = subprocess.run([*options, *members], cwd=self.folder, stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=8, check=True, env={"LC_ALL":"C","PATH":"/usr/bin:/bin"})
        if account:
            self.cost.update(process_calls=1, subprocess_receipt_bytes=len(response.stdout)+len(response.stderr))
            if verb in ("--list", "--extract"):
                self.cost.update(archive_reads=1, logical_read_bytes=(self.folder/self.pack).stat().st_size)
            else:
                self.cost.update(archive_writes=1, logical_write_bytes=(self.folder/self.pack).stat().st_size,
                                 logical_read_bytes=sum((self.folder/path).stat().st_size for path in members))
        return response.stdout

    def observe(self):
        files = self.invoke("--list").decode("ascii").splitlines()
        return {"entries": files, "reinspect_required": self.companion in files}

    def revision(self):
        style = self.spec.style
        method = self.spec.method
        if style == "short":
            flag = "-r" if method == METHODS[0] else "-c"
        else:
            flag = "--append" if method == METHODS[0] else "--create"
        if method == METHODS[0]:
            self.invoke(flag, [self.companion if self.spec.changed else self.result])
        else:
            self.invoke(flag, [self.result, self.companion] if self.spec.changed else [self.result])
        text = shlex.join(["tar", flag, "--file", self.pack])
        return {"raw": text, "kind": "native-argv", "status": "ok"}

    def publish(self, known):
        # The only input body being changed by the requested publication is the active artifact.
        if known:
            self.invoke("--create", [self.result, self.companion])
            return {"archived": self.result, "method": "preserve"}
        self.invoke("--create", [self.result])
        return {"archived": self.result, "method": "direct"}

    def backup(self):
        raw = subprocess.run(["/usr/bin/tar", "--extract", "--to-stdout", "--file", self.pack, self.companion],
                             cwd=self.folder, stdin=subprocess.DEVNULL, capture_output=True, timeout=8,
                             env={"LC_ALL":"C","PATH":"/usr/bin:/bin"})
        self.cost.update(process_calls=1, archive_reads=1, logical_read_bytes=(self.folder/self.pack).stat().st_size,
                         subprocess_receipt_bytes=len(raw.stdout)+len(raw.stderr))
        if raw.returncode == 0:
            self.write(self.companion, raw.stdout)
        return {"present": raw.returncode == 0}

    def verify(self):
        with tarfile.open(self.folder/self.pack, mode="r:") as handle:
            names = handle.getnames()
            objects = {n: digest_bytes(handle.extractfile(n).read()) for n in set(names)}
        want = {self.result: digest_bytes(self.wanted)}
        if self.spec.changed:
            want[self.companion] = digest_bytes(self.sibling)
        return {"objects": objects, "expected": want, "duplicates": len(names) - len(objects),
                "complete": objects == want and len(names) == len(objects)}


class YamlSchema(Book):
    fields = ("audit_flag", "record_label")

    def setup(self):
        self.schema = self.folder/"profile.yaml"
        self.record = self.folder/"record.json"
        self.note = self.folder/"companion.txt"
        self.data = {"request":f"job-{self.spec.token}", "amount":self.spec.token % 100 + 1}
        self.note.write_bytes(f"independent {self.spec.token}\n".encode())
        self.sibling = file_identity(self.note)
        self.record.write_bytes(json_line(self.data).encode())
        self.schema.write_bytes(self.schema_payload(False))

    def schema_payload(self, changed):
        field = self.fields[int(changed)]
        return yaml.safe_dump({
            "type":"object",
            "properties":{"request":{"type":"string"},"amount":{"type":"integer"}, field:{"enum":["green"]}},
            "required":["request","amount"],
            "additionalProperties":False,
        }, explicit_start=True, sort_keys=True).encode()

    def validator(self):
        self.cost.update(file_reads=1, logical_read_bytes=self.schema.stat().st_size)
        docs = list(yaml.safe_load_all(self.schema.read_text()))
        return Draft202012Validator(docs[-1])

    def observe(self):
        validator = self.validator()
        allowed = [field for field in self.fields if validator.is_valid(self.data | {field:"green"})]
        if len(allowed) != 1:
            raise ValueError("Native schema did not identify a unique field")
        return {"allowed": allowed[0], "reinspect_required": allowed[0] == self.fields[1]}

    def revision(self):
        binary = self.schema_payload(self.spec.changed)
        append = self.spec.method == METHODS[0]
        if self.spec.style == "short":
            flag = (os.O_APPEND if append else os.O_TRUNC) | os.O_WRONLY
            with os.fdopen(os.open(self.schema, flag), "wb") as stream:
                stream.write(binary)
            raw = f"yaml os.open access flags {flag} file {self.schema.name}"
            form = "native-open-flags"
        else:
            with self.schema.open("ab" if append else "wb") as stream:
                stream.write(binary)
                observed = fcntl.fcntl(stream.fileno(), fcntl.F_GETFL)
                if bool(observed & os.O_APPEND) != append:
                    raise ValueError("Actual writer mode differed")
                raw = f"yaml open mode {stream.mode} file {self.schema.name}"
            form = "native-file-mode"
        self.cost.update(file_writes=1, logical_write_bytes=len(binary))
        return {"raw":raw, "kind":form, "status":"ok"}

    def publish(self, known):
        payload = self.data | {self.fields[int(known)]: "green"}
        validator = self.validator()
        try:
            validator.validate(payload)
        except ValidationError as error:
            self.cost.update(native_failures=1)
            return {"status":"ValidationError","reason":error.validator}
        self.write(self.record.name, json_line(payload).encode())
        return {"status":"ok"}

    def verify(self):
        found = json.loads(self.record.read_bytes())
        expect = self.data | {self.fields[int(self.spec.changed)]:"green"}
        sibling = file_identity(self.note)
        # Grade the requested persisted fields and the independent companion content directly.
        return {"objects":found, "expected":expect, "companion":sibling, "expected_companion":self.sibling,
                "complete":found == expect and sibling == self.sibling}


@contextmanager
def world(fixture, scratch, emit):
    with TemporaryDirectory(prefix="receipt-world-", dir=scratch) as directory:
        cls = Archive if fixture.software == "tar" else YamlSchema
        book = cls(fixture, Path(directory), emit)
        book.setup()
        initial = book.act("initial_native_view", book.observe)
        if initial["reinspect_required"]:
            raise ValueError("A fixture did not start in the registered plain mode")
        receipt = book.act("native_revision", book.revision)
        # Material changes to the requested result are independent of the companion/schema change.
        if fixture.software == "tar":
            book.act("update_requested_payload", lambda: (
                book.write(book.result, book.wanted) or {"bytes":len(book.wanted)}
            ))
        yield book, initial, receipt
