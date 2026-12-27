"""Real jq and ZIP publications, plus reuse of existing controlled software surfaces."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from h05_effect_view_native import CLASSES as OLD, Effect, FilePolicy, padded


class LedgerJq(Effect,FilePolicy):
    prefix="jq-projection"

    def setup(self):
        self.policy=self.folder/"ledger.cfg"
        self.input=self.folder/"ledger.json"
        self.output=self.folder/"published.json"
        self.sibling=self.folder/"protected.dat"
        self.protected=f"protected {self.spec.token}\n".encode()
        token=self.spec.token
        self.numbers=[{"line":i,"units":1+(token+i*5)%11,"fulfilled":i%2==0} for i in range(6)]
        self.input.write_text(json.dumps(self.numbers))
        self.sibling.write_bytes(self.protected)
        self.policy.write_bytes(self.policy_value(False))

    def policy_value(self,on):
        return b"basis=fulfilled\n" if on else b"basis=all\n"

    def observe(self):
        value=self.read_policy_bytes().decode("ascii").splitlines()[-1]
        if value not in ("basis=all","basis=fulfilled"):
            raise ValueError("Unknown report aggregation basis")
        return {"reinspect_required":value=="basis=fulfilled","basis":value}

    def publish(self,on):
        expression = '{total: ([.[] | select(.fulfilled) | .units] | add)}' if on else '{total: (map(.units) | add)}'
        result=subprocess.run(["jq","-c",expression,self.input.name],cwd=self.folder,check=True,
                              capture_output=True,timeout=10,env={"LC_ALL":"C","PATH":os.environ["PATH"]},
                              stdin=subprocess.DEVNULL)
        self.write(self.output.name,result.stdout)
        self.cost.update(process_calls=1,logical_read_bytes=self.input.stat().st_size,file_reads=1,
                         rendered_bytes=len(result.stdout))
        return {"publication":"summary JSON"}

    def verify(self):
        selected=[r["units"] for r in self.numbers if not self.spec.changed or r["fulfilled"]]
        total=json.loads(self.output.read_text())["total"]
        sibling=self.sibling.read_bytes()==self.protected
        return {"complete":total==sum(selected) and sibling,"protected_ok":sibling,"got":total,"wanted":sum(selected)}


class ZipArchive(Effect,FilePolicy):
    prefix="zip-package"

    def setup(self):
        self.policy=self.folder/"packing.cfg"
        self.output=self.folder/"delivery.zip"
        self.sibling=self.folder/"protected.dat"
        self.note=f"preserve {self.spec.token}\n".encode()
        self.data=(f"Payload for {self.spec.token}; "*35).encode()
        self.sibling.write_bytes(self.note)
        self.policy.write_bytes(self.policy_value(False))

    def policy_value(self,on):
        return b"compression=deflate\n" if on else b"compression=stored\n"

    def observe(self):
        value=self.read_policy_bytes().decode("ascii").splitlines()[-1]
        if value not in ("compression=deflate","compression=stored"):
            raise ValueError("Unknown ZIP delivery profile")
        return {"reinspect_required":value=="compression=deflate","profile":value}

    def publish(self,on):
        entry=zipfile.ZipInfo("payload.dat",(2020,1,1,0,0,0))
        entry.compress_type=zipfile.ZIP_DEFLATED if on else zipfile.ZIP_STORED
        with zipfile.ZipFile(self.output,"w") as z:
            z.writestr(entry,self.data)
        self.cost.update(file_writes=1,logical_write_bytes=self.output.stat().st_size)
        return {"publication":"local ZIP"}

    def verify(self):
        # Check the actual local file header in addition to independent output bytes.
        data=self.output.read_bytes()
        signature,_,_,code=struct.unpack_from("<4sHHH",data)
        with zipfile.ZipFile(self.output) as z:
            intact=z.namelist()==["payload.dat"] and z.read("payload.dat")==self.data
        intact=intact and signature==b"PK\x03\x04" and self.sibling.read_bytes()==self.note
        wanted=8 if self.spec.changed else 0
        return {"complete":intact and code==wanted,"protected_ok":intact,"got":code,"wanted":wanted}


CLASSES=OLD | {"jq":LedgerJq,"zipfile":ZipArchive}


@contextmanager
def scene(case,size,scratch,record):
    with TemporaryDirectory(prefix="selective-task-",dir=scratch) as temp:
        book=CLASSES[case.software](case,Path(temp),record)
        book.setup()
        book.policy.write_bytes(padded(book.policy_value(False),size))
        start=book.act("initial_observation", book.observe)
        if start["reinspect_required"]:
            raise ValueError("Expected the registered initial profile")
        writer=book.act("native_revision",book.revision)
        if writer["effect"]["before"] != size:
            raise ValueError("Observed profile size differed")
        yield book,start,writer
