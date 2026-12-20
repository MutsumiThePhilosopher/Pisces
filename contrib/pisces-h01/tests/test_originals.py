"""Operator input is data only, explicitly bound, independent of HOME and replay."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from pisces_h01.codec import canonical,hashed,Rejected,Fault
from pisces_h01.continuity.journal import uuid4
from sandbox import originals,period_epoch
import test_output_amendment


class Reading(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name).resolve()
        self.identity={"instance":os.urandom(16).hex(),"profile":"synthetic"}
        self.name="第二本-2.csv"
        self.data='a,b\n1,"$(touch should-never-execute)"\n'.encode()
        self.item=dict(name=self.name,description="Original material",
            sha256=hashlib.sha256(self.data).hexdigest(),bytes=len(self.data))
        self.info=dict(schema=originals.SCHEMA,files=[self.item])

    def put(self,header=None,data=None):
        return originals.install(self.base,self.identity,io.BytesIO(
            canonical(header or self.info).encode()+b"\n"+(self.data if data is None else data)))

    def test_no_default_attachments_cross_identity_use_or_web_grant(self):
        src=self.put()
        self.assertEqual(self.put(),src)
        self.assertEqual((src.directory/self.name).read_bytes(),self.data)
        self.assertFalse((self.base/"should-never-execute").exists())
        bind=lambda i,s:originals.verify(self.base,i,s)
        with self.assertRaises(Rejected):
            bind(dict(self.identity,instance="0"*32),src.stamp)
        with self.assertRaises(Rejected):
            bind(self.identity,"../"+src.stamp)
        p=SimpleNamespace(purpose="synthetic",web_reads=0,managed_image=True,paired_dm=True)
        use=lambda o:originals.for_grant(self.base,self.identity,p,o)
        self.assertIsNone(use({}))
        carry=dict(reading=src.stamp)
        self.assertEqual(use(carry),src)
        p.web_reads=1
        with self.assertRaises(Rejected):
            use(carry)
        p.web_reads=0
        p.purpose="private"
        folder=self.base/("span-"+uuid4())
        folder.mkdir(mode=0o700)
        terms=dict(id=folder.name[5:],guard=hashed(self.identity),owl=period_epoch.OWL,**carry)
        stamp=hashed(terms)
        originals.write_private(folder/"authority",canonical(dict(terms=terms,stamp=stamp)).encode())
        carry.update(span=terms["id"],authority=stamp,owl=terms["owl"])
        self.assertEqual(use(carry),src)
        for key in ("reading","authority","owl"):
            with self.assertRaises(Rejected):
                use(dict(carry,**{key:"0"*64}))

    def test_live_span_checks_the_installed_identity_and_reading_before_admission(self):
        from sandbox.period_span import check_reading
        collection=self.put()
        data=dict(owl=period_epoch.OWL,reading=collection.stamp)
        self.assertEqual(check_reading(self.base,self.identity,data,True),collection)
        self.assertIsNone(check_reading(self.base,self.identity,{},False))
        for terms,funded in ((data,False), (dict(data,owl=False),True),
                             (dict(data,reading=hashed("absent")),True)):
            with self.subTest(funded=funded), self.assertRaises((Rejected,Fault,OSError)):
                check_reading(self.base,self.identity,terms,funded)
        with self.assertRaises(Rejected):
            check_reading(self.base,dict(self.identity,instance="unrelated"),data,True)

    def test_catalogue_limits_digests_and_partial_streams(self):
        for x in (dict(bytes=0),dict(bytes=True),dict(bytes=originals.SIZE+1),
                  dict(sha256="0"*64),dict(description="data\nnot a prompt"),dict(extra=1),
                  *(dict(name=n) for n in ("../a.csv","/tmp/a.xlsx","a;b.md",
                         "k.csv\nw","x.py","-rf.md",".hidden.csv","a/b.md"))):
            with self.subTest(keys=list(x)),self.assertRaises(Rejected):
                self.put(dict(self.info,files=[dict(self.item,**x)]))
        for data in (b"",self.data+b"1",self.data[:-1]):
            with self.assertRaises(Rejected):
                self.put(data=data)
        with self.assertRaises(Rejected):
            self.put(dict(self.info,files=[self.item]*2))
        self.assertFalse(list(self.base.glob("source-books/*")))

    def test_tamper_link_and_addition_fail_before_mount(self):
        src=self.put()
        path=src.directory/self.name
        def fails():
            with self.assertRaises((Rejected,Fault)):
                originals.verify(self.base,self.identity,src.stamp)
        os.link(path,self.base/"other")
        fails()
        (self.base/"other").unlink()
        path.chmod(0o644)
        fails()
        path.write_bytes(b"x"*len(self.data))
        path.chmod(0o444)
        fails()
        src.directory.chmod(0o755)
        path.unlink()
        path.symlink_to(self.base)
        src.directory.chmod(0o555)
        fails()
        src.directory.chmod(0o755)
        path.unlink()
        path.write_bytes(self.data)
        path.chmod(0o444)
        (src.directory/"extra").touch()
        src.directory.chmod(0o555)
        fails()

    def test_operator_scope_in_receipt_without_an_extra_allowance(self):
        case=test_output_amendment.Amendment()
        case.setUp()
        c=case.c
        src=self.put()
        obj=dict(c.obj,reading=src.stamp)
        self.assertEqual(c.bind(reading=src.stamp),(hashed(obj),case.spent,c.now-600))
        self.assertLess(len(canonical(obj).encode()),2048)
        with self.assertRaises(Rejected):
            c.bind(reading="../other")
        ok=dict(obj,schema=period_epoch.CONTINUE,allow=period_epoch.FOLLOW)
        self.assertTrue(period_epoch.same_scope(ok,obj))
        self.assertFalse(period_epoch.same_scope(dict(ok,reading="0"*64),obj))
        self.assertFalse(period_epoch.same_scope(ok,c.obj))
        self.assertTrue(period_epoch.same_scope({k:v for k,v in ok.items() if k!="reading"},obj))
