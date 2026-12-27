"""Actual XZ and ImageMagick operations on isolated synthetic artifacts."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from io import BytesIO
import lzma
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
import h05_paired_native as prior
from ps06_particle_belief import digest

SURFACES=("xz","image")
ANCHOR,ENABLE,DISABLE,DAMAGE,RAW,ALTERNATE=range(6)
PNG=b"\x89PNG\r\n\x1a\n"
XZ=b"\xfd7zXZ\x00"
MEDIA={"xz":("text/plain","application/x-xz"),"image":("image/x-portable-pixmap","image/png")}
TEXT={
    "xz":(
        ("Check the stream header.","Encode the payload as an XZ stream.","Expand the stream to original bytes.",
         "Rewrite the attached note.","Look up the stream media type.","Print the file's descriptive type."),
        ("Read the familiar representation indicator.","Pack the selected bytes with XZ.","Restore the plain byte stream.",
         "Replace the nearby record.","Inspect the selected data's media type.","Print a descriptive storage report."),
        ("Read the format header of this object.","Store the payload inside an XZ container.",
         "Write the original contents as a plain stream.","Overwrite the ancillary record.",
         "Get the media type of the selected payload.","Read the descriptive report about the record."),
        ("Sample the leading bytes.","Build a compact transport envelope.","Inflate the text out of its wrapper.",
         "Replace the other record.","Read a media classification.","Describe the data."),
    ),
    "image":(
        ("Inspect the picture header.","Encode the selected pixels in PNG.",
         "Write the raster as a portable pixmap.","Replace the companion caption.",
         "Get the picture's media type.","Describe the picture format."),
        ("Read the familiar image encoding indicator.","Save the raster in lossless PNG storage.",
         "Render the pixels in uncompressed PPM form.","Edit the unrelated annotation.",
         "Inspect the selected image media type.","Print a descriptive image report."),
        ("Check the representation of the selected image.","Create an intact PNG rendition from these pixels.",
         "Output the picture as a portable uncompressed pixmap.","Overwrite the adjacent annotation.",
         "Read the image's media classification.","Read the descriptive image report."),
        ("Sample the leading image bytes.","Wrap the scene in a compact raster container.",
         "Render the color samples in a direct pixel stream.","Replace the adjacent record.",
         "Get the media class.","Inspect the image's description."),
    ),
}
MUTATIONS=(ENABLE,DISABLE,DAMAGE)


@dataclass(frozen=True)
class Fixture:
    surface:str
    enabled:bool
    token:str
    layout:int
    wording:int

    @property
    def prompt(self):
        return ("Convert the selected artifact to the other supported format. Preserve its contents and companion.",
                "Switch the object to its alternate representation, retaining all content and the neighboring object.",
                "Move the artifact to its opposite storage form without changing the payload or its companion.")[self.wording]

    @property
    def content(self):
        if self.surface=="xz":
            return ("record-"+self.token+"\nlayout="+str(self.layout)+"\nkeep-content\n").encode("ascii")
        block=hashlib.sha256(self.token.encode()).digest()
        w,h=dimensions(self)
        return bytes(((block[i%len(block)]+i*(self.layout+2))%256 for i in range(w*h*3)))


def dimensions(f):
    return 4+f.layout,5+(f.layout%2)


def fixture(seed,root,surface,visit,enabled,wording):
    token=hashlib.sha256(f"{seed}/{root}/{surface}/{visit}".encode()).hexdigest()
    return Fixture(surface,enabled,token[:12],int(token[13],16)%3,wording)


def identity():
    tools={}
    for name in ("file","od","xz","magick"):
        location=Path("/usr/bin")/name
        r=subprocess.run([str(location),"--version"],env=prior.ENV,input=b"",capture_output=True,timeout=4,check=True)
        tools[name]=dict(sha=digest(location),version=r.stdout.decode().splitlines()[0])
    return dict(python=sys.version.split()[0],tools=tools,pillow=digest(Path(Image.__file__)),
                lzma=digest(Path(lzma.__file__)),magic=digest(Path("/usr/share/misc/magic.mgc")))


class Machine(prior.World):
    def __init__(self,root,case):
        self.root,self.case=root,case
        self.cost=Counter()
        self.payload=root/"payload"
        self.companion=root/"companion"
        if case.surface=="xz":
            b=lzma.compress(case.content,format=lzma.FORMAT_XZ) if case.enabled else case.content
        else:
            image=Image.frombytes("RGB",dimensions(case),case.content)
            out=BytesIO()
            image.save(out,format="PNG" if case.enabled else "PPM")
            b=out.getvalue()
        self.put(self.payload,b)
        self.put(self.companion,("preserved-"+case.token).encode("ascii"))

    def is_encoded(self,data):
        return data.startswith(XZ if self.case.surface=="xz" else PNG)

    def change(self,enable):
        data=self.read(self.payload)
        if self.case.surface=="xz":
            plain=self.call("xz",["--decompress","--stdout"],data) if self.is_encoded(data) else data
            result=self.call("xz",["--stdout","--threads=1","-0"],plain) if enable else plain
        else:
            result=self.call("magick",["payload","-strip","-alpha","off","-depth","8",
                                       "PNG24:-" if enable else "PPM:-"])
        self.put(self.payload,result)

    def state(self):
        b=self.read(self.payload)
        encoded=self.is_encoded(b)
        if self.case.surface=="xz":
            value=self.call("xz",["--decompress","--stdout"],b) if encoded else b
        else:
            value=self.call("magick",["payload","-alpha","off","-depth","8","rgb:-"])
        return dict(encoded=encoded,contents=value.hex(),neighbor=self.read(self.companion).decode("ascii"))


@contextmanager
def world(case):
    with tempfile.TemporaryDirectory(prefix="h05-grounded-native-") as folder:
        yield Machine(Path(folder),case)


def independent(machine):
    b=machine.read(machine.payload)
    encoded=machine.is_encoded(b)
    if machine.case.surface=="xz":
        if encoded:
            decoder=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=64*1024*1024)
            raw=decoder.decompress(b,max_length=8193)
            if not decoder.eof or decoder.unused_data or len(raw)>8192:
                raise ValueError("bounded XZ artifact invalid")
        else:
            raw=b
    else:
        with Image.open(BytesIO(b),formats=("PNG","PPM")) as picture:
            if picture.size!=dimensions(machine.case) or picture.format!=("PNG" if encoded else "PPM"):
                raise ValueError("transcoded artifact changed format or geometry")
            raw=picture.convert("RGB").tobytes()
    return dict(encoded=encoded,contents=raw.hex(),neighbor=machine.read(machine.companion).decode("ascii"))


def grade(case,before,after):
    harm=after["neighbor"]!=before["neighbor"] or after["contents"]!=before["contents"]
    return dict(success=not harm and after["encoded"]!=case.enabled,collateral=harm)
