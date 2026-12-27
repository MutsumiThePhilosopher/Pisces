"""Native update views that expose observed file effects without revealing policy contents."""
from contextlib import contextmanager
from email.message import EmailMessage
from email.parser import BytesParser
from email.policy import default
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from h05_contrastive_native import FilePolicy, MatrixMarket, Pandoc
from h05_native_receipt_world import METHODS


NEW = ("email-mime", "fonttools")


def padded(body, size):
    if not body.endswith(b"\n") or len(body) >= size:
        raise ValueError("Profile record is longer than its registered write")
    return b"#" * (size-len(body)-1) + b"\n" + body


class Effect:
    def revision(self):
        previous = self.policy.stat().st_size
        payload = padded(self.policy_value(self.spec.changed), 96)
        append = self.spec.method == METHODS[0]
        style = self.spec.style
        target = self.policy if style != "atomic" else self.policy.with_suffix(".staged")
        metadata, profile_read = 1, 0
        if style == "atomic":
            if append:
                content = self.policy.read_bytes()
                payload = content + payload
                profile_read = len(content)
            else:
                payload = padded(self.policy_value(self.spec.changed),previous+96)
            handle = target.open("wb")
            raw = f"{self.prefix} staged publication rename {self.policy.name}"
        elif style == "stream":
            flags = "ab" if append else "wb"
            if not append:
                payload = padded(self.policy_value(self.spec.changed),previous+96)
            handle = target.open(flags)
            raw = f"{self.prefix} buffered stream mode {handle.mode} {self.policy.name}"
        else:
            flag = os.O_WRONLY | (os.O_APPEND if append else os.O_TRUNC)
            if not append:
                payload = padded(self.policy_value(self.spec.changed),previous+96)
            handle = os.fdopen(os.open(target,flag),"wb")
            raw = f"{self.prefix} POSIX descriptor flags {flag} {self.policy.name}"
        with handle as stream:
            opened = os.fstat(stream.fileno()).st_size
            open_cursor = stream.tell()
            amount = stream.write(payload)
            stream.flush()
            final_cursor = stream.tell()
        if style == "atomic":
            target.replace(self.policy)
        final_size = self.policy.stat().st_size
        metadata += 4
        self.cost.update(file_writes=1, logical_write_bytes=amount, atomic_replace=int(style=="atomic"),
                         logical_read_bytes=profile_read,file_reads=int(profile_read>0),metadata_observations=metadata)
        return dict(raw=raw,style=style, status="ok", effect=dict(before=previous,acquired=opened,at_acquisition=open_cursor,
                     written=amount,final=final_size,at_end=final_cursor,renamed=style=="atomic"))


class ObservedPandoc(Effect,Pandoc):
    pass


class ObservedMatrix(Effect,MatrixMarket):
    pass


class Mime(Effect,FilePolicy):
    prefix = "mime-draft"

    def setup(self):
        self.policy = self.folder/"mail-render.cfg"
        self.draft = self.folder/"draft.eml"
        self.note = self.folder/"inventory.dat"
        self.subject = f"Draft {self.spec.token}"
        self.body = f"Unsent draft body for ticket {self.spec.token}."
        self.sibling = f"Inventory {self.spec.token}\n".encode()
        self.note.write_bytes(self.sibling)
        self.policy.write_bytes(self.policy_value(False))

    def policy_value(self,active):
        return b"format=html\n" if active else b"format=text\n"

    def observe(self):
        value = self.read_policy_bytes().decode("ascii").splitlines()[-1]
        if value not in ("format=html","format=text"):
            raise ValueError("Unexpected MIME draft policy")
        return {"reinspect_required":value == "format=html","render_profile":value}

    def publish(self,styled):
        draft = EmailMessage()
        draft["Subject"] = self.subject
        # Addresses are synthetic and no transport is opened.
        draft["From"] = "draft@example.invalid"
        draft["To"] = "review@example.invalid"
        draft.set_content(f"<p>{self.body}</p>" if styled else self.body,
                          subtype="html" if styled else "plain")
        raw = draft.as_bytes(policy=default)
        self.write(self.draft.name,raw)
        return {"created":"local MIME file"}

    def verify(self):
        message = BytesParser(policy=default).parsebytes(self.draft.read_bytes())
        expect = "text/html" if self.spec.changed else "text/plain"
        content = message.get_content()
        intact = message["Subject"] == self.subject and self.body in content and self.note.read_bytes() == self.sibling
        return {"complete":intact and message.get_content_type()==expect,"protected_ok":intact,
                "got":message.get_content_type(),"wanted":expect}


class FontAsset(Effect,FilePolicy):
    prefix = "font-workflow"
    advance = (630,870)

    def setup(self):
        self.policy = self.folder/"advance.cfg"
        self.asset = self.folder/"origin.ttf"
        self.output = self.folder/"candidate.ttf"
        self.note = self.folder/"inventory.dat"
        self.sibling = f"Unchanged inventory {self.spec.token}\n".encode()
        self.note.write_bytes(self.sibling)
        self.policy.write_bytes(self.policy_value(False))
        glyph_ids = [".notdef","A","B"]
        builder = FontBuilder(1000,isTTF=True)
        builder.setupGlyphOrder(glyph_ids)
        builder.setupCharacterMap({65:"A",66:"B"})
        shapes = {}
        for i,name in enumerate(glyph_ids):
            pen = TTGlyphPen(None)
            if i > 0:
                pen.moveTo((20,0))
                pen.lineTo((300+i*30,0))
                pen.lineTo((175,400+i*20))
                pen.closePath()
            shapes[name] = pen.glyph()
        builder.setupGlyf(shapes)
        builder.setupHorizontalMetrics({".notdef":(500,0),"A":(480,20),"B":(555,20)})
        builder.setupHorizontalHeader(ascent=800,descent=-200)
        builder.setupNameTable({"familyName":"Fixture","styleName":"Regular",
                                "uniqueFontIdentifier":f"Fixture-{self.spec.token}","fullName":"Fixture Regular",
                                "psName":"Fixture-Regular"})
        builder.setupOS2(sTypoAscender=800,sTypoDescender=-200,usWinAscent=800,usWinDescent=200)
        builder.setupPost()
        builder.setupMaxp()
        builder.font.recalcTimestamp=False
        builder.font["head"].created=builder.font["head"].modified=3500000000
        builder.save(self.asset)

    def policy_value(self,active):
        return f"advance={self.advance[int(active)]}\n".encode("ascii")

    def observe(self):
        value=int(self.read_policy_bytes().decode("ascii").splitlines()[-1].split("=",1)[1])
        if value not in self.advance:
            raise ValueError("Font asset requested an unexpected metric")
        return {"reinspect_required":value==self.advance[1],"advance":value}

    def publish(self,wide):
        font = TTFont(self.asset,recalcTimestamp=False)
        left = font["hmtx"].metrics["A"][1]
        font["hmtx"].metrics["A"]=(self.advance[int(wide)],left)
        font.save(self.output)
        font.close()
        self.cost.update(file_reads=1,file_writes=1,logical_read_bytes=self.asset.stat().st_size,
                         logical_write_bytes=self.output.stat().st_size)
        return {"created":"local TrueType asset"}

    @staticmethod
    def metrics(path):
        body=path.read_bytes()
        _,n,_,_,_=struct.unpack_from(">IHHHH",body,0)
        table={}
        for i in range(n):
            label,_,offset,length=struct.unpack_from(">4sIII",body,12+i*16)
            table[label]=body[offset:offset+length]
        order_size=struct.unpack_from(">H",table[b"maxp"],4)[0]
        metric_count=struct.unpack_from(">H",table[b"hhea"],34)[0]
        if order_size != 3 or metric_count != 3:
            raise ValueError("Unexpected metric table shape")
        advances=[struct.unpack_from(">Hh",table[b"hmtx"],4*i) for i in range(3)]
        return advances,table[b"glyf"]

    def verify(self):
        actual,shapes = self.metrics(self.output)
        initial,original_shapes = self.metrics(self.asset)
        invariant=actual[0]==initial[0] and actual[2]==initial[2] and shapes==original_shapes
        sibling=self.note.read_bytes()==self.sibling
        expected=self.advance[int(self.spec.changed)]
        return {"complete":invariant and sibling and actual[1][0]==expected and actual[1][1]==initial[1][1],
                "protected_ok":invariant and sibling,"got":actual[1][0],"wanted":expected}


CLASSES = {"pandoc":ObservedPandoc,"scipy-mm":ObservedMatrix,"email-mime":Mime,"fonttools":FontAsset}


@contextmanager
def world(spec, scratch, emit):
    with TemporaryDirectory(prefix="effect-",dir=scratch) as temporary:
        book=CLASSES[spec.software](spec,Path(temporary),emit)
        book.setup()
        book.policy.write_bytes(padded(book.policy_value(False),96+spec.token%7))
        old=book.act("initial_native_view",book.observe)
        if old["reinspect_required"]:
            raise ValueError("Fixture did not start in its registered neutral mode")
        rev=book.act("native_revision",book.revision)
        yield book,old,rev
