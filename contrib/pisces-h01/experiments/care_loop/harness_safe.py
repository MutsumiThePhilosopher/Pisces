"""Research-only trusted-host journal storage, no provider or real action."""
from dataclasses import dataclass
from hashlib import sha256
import fcntl,json,os,stat
from copy import deepcopy
from pathlib import Path
from .harness import Journal,enc,LIMIT,decode,KINDS
from .intervention import _journal_state,_valid_id,_ID,_digest

@dataclass(frozen=True)
class Checkpoint:
    count:int
    digest:str
    def __post_init__(self):
        if type(self.count) is not int or not 1<=self.count<=20000 or type(self.digest) is not str or len(self.digest)!=64 or any(c not in '0123456789abcdef' for c in self.digest):raise ValueError('invalid trusted checkpoint')

def _strict(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate member')
        out[k]=v
    return out

def _root(path):
    p=Path(path)
    if not p.is_absolute() or '..' in p.parts or len(p.parts)<2:raise ValueError('absolute dedicated root required')
    flags=os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_RDONLY
    fd=os.open('/',flags)
    try:
        for part in p.parts[1:]:
            new=os.open(part,flags,dir_fd=fd);os.close(fd);fd=new
        s=os.fstat(fd)
        if s.st_uid!=os.geteuid() or s.st_mode&0o077:raise ValueError('root must be owned private directory (0700)')
        return fd
    except BaseException:
        os.close(fd);raise

class SafeJournal(Journal):
    def __init__(self,root,name='journal.jsonl',*,create=False,resume=False,checkpoint=None):
        if not isinstance(name,str) or name in ('','.','..') or '/' in name or '\\' in name or len(name)>120:raise ValueError('simple journal filename required')
        if checkpoint is not None and type(checkpoint) is not Checkpoint:raise ValueError('trusted checkpoint type required')
        if create and (resume or checkpoint is not None):raise ValueError('new journal cannot resume')
        if resume and type(checkpoint) is not Checkpoint:raise ValueError('resume requires independently trusted checkpoint')
        self.path=Path(root)/name;self.name=name;self._rows=[];self._last='0'*64;self._size=0;self.fd=None;self.rootfd=None;self.writable=create or resume;self.poisoned=False
        try:
            self.rootfd=_root(root)
            flags=os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK
            if create:flags|=os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_APPEND
            elif resume:flags|=os.O_RDWR|os.O_APPEND
            else:flags|=os.O_RDONLY
            self.fd=os.open(name,flags,0o600,dir_fd=self.rootfd)
            self._identity()
            fcntl.flock(self.fd,(fcntl.LOCK_EX if self.writable else fcntl.LOCK_SH)|fcntl.LOCK_NB)
            if create:
                self.add('header','synthetic',{'schema':1,'synthetic':True});os.fsync(self.rootfd)
            else:
                raw=b''
                while len(raw)<=LIMIT:
                    p=os.read(self.fd,min(65536,LIMIT+1-len(raw)))
                    if not p:break
                    raw+=p
                if not raw.endswith(b'\n') or len(raw)>LIMIT:raise ValueError('invalid journal size or truncated frame')
                for line in raw.splitlines():
                    frame=json.loads(line,object_pairs_hook=_strict);digest=frame.pop('digest')
                    self.validate(frame)
                    if digest!=sha256(enc(frame)).hexdigest() or line!=enc(dict(frame,digest=digest)):raise ValueError('frame integrity mismatch')
                    self._rows.append(frame);self._last=digest
                if not self.rows or self.rows[0]['kind']!='header' or self.rows[0]['data']!={'schema':1,'synthetic':True}:raise ValueError('not synthetic journal')
                self._size=len(raw)
                if checkpoint is not None and checkpoint!=self.checkpoint():raise ValueError('trusted checkpoint mismatch')
                self.action_state()
        except BaseException:
            self.close();raise
    def _identity(self):
        a=os.fstat(self.fd);b=os.stat(self.name,dir_fd=self.rootfd,follow_symlinks=False)
        if not stat.S_ISREG(a.st_mode) or not stat.S_ISREG(b.st_mode) or a.st_nlink!=1 or b.st_nlink!=1 or a.st_uid!=os.geteuid() or a.st_mode&0o077 or (a.st_dev,a.st_ino)!=(b.st_dev,b.st_ino):raise ValueError('unsafe journal leaf')
    @property
    def rows(self):
        """Detached immutable sequence; nested edits affect only the copy."""
        return tuple(deepcopy(self._rows))
    @property
    def last(self):return self._last
    @property
    def size(self):return self._size
    @staticmethod
    def _digest_ok(value):
        return type(value) is str and len(value)==64 and all(c in "0123456789abcdef" for c in value)
    @staticmethod
    def _label(value):
        return type(value) is str and 0<len(value)<=160 and bool(value.strip())
    def validate(self,r):
        if (type(r) is not dict or set(r)!={"seq","prev","kind","scope","data"} or
            type(r["seq"]) is not int or r["seq"]!=len(self._rows) or r["prev"]!=self._last or
            type(r["kind"]) is not str or r["kind"] not in KINDS or
            not self._label(r["scope"]) or type(r["data"]) is not dict or
            (r["kind"]=="header")!= (not self._rows) or len(self._rows)>=20000):
            raise ValueError("invalid journal frame")
        self._semantic(r,self._rows)
    def _semantic(self,r,rows):
        k,s,d=r["kind"],r["scope"],r["data"]
        if k=="header":
            if s!="synthetic" or set(d)!={"schema","synthetic"} or type(d["schema"]) is not int or d["schema"]!=1 or d["synthetic"] is not True:
                raise ValueError("invalid synthetic header")
        elif k=="action":
            try:a=decode(k,d)
            except (KeyError,TypeError,ValueError) as exc:raise ValueError("invalid action schema") from exc
            if (a.scope!=s or not self._label(a.goal) or (type(a.action_id) is not str or not _ID.fullmatch(a.action_id)) or
                not self._digest_ok(a.signature) or not self._digest_ok(a.effect_key) or
                type(a.at) is not int or a.at<0 or type(a.cost) not in (int,float) or
                type(d.get("refs")) is not list or not a.refs or
                not all(self._label(ref) for ref in a.refs) or len(set(a.refs))!=len(a.refs) or
                len(a.refs)>128 or type(a.reason) is not str or len(a.reason)>4096):
                raise ValueError("invalid action fields or scope")
            existing=[decode("action",x["data"]) for x in rows if x["kind"]=="action" and x["scope"]==s]
            _journal_state(existing+[a])
            receipts=[x for x in rows if x["scope"]==s and x["kind"]=="effect" and x["data"].get("action_id")==a.action_id]
            if a.kind in ("succeeded","declined") and len(receipts)!=1:
                raise ValueError("verified terminal requires unique effect receipt")
        elif k in ("effect","message"):
            expected={"action_id","operation","key","content"} if k=="effect" else {"action_id","channel","key","question","response","declined"}
            if set(d)!=expected or (type(d["action_id"]) is not str or not _ID.fullmatch(d["action_id"])) or not _valid_id(d["key"]):
                raise ValueError("invalid synthetic receipt schema")
            existing=[decode("action",x["data"]) for x in rows if x["kind"]=="action" and x["scope"]==s]
            recorded=_journal_state(existing)[0];pair=recorded.get(d["action_id"])
            if pair is None or pair[1] is not None or any(x["scope"]==s and x["kind"]==k and x["data"].get("action_id")==d["action_id"] for x in rows):
                raise ValueError("receipt lacks unique pending reservation")
            a=pair[0]
            if _digest((s,a.operation,d["key"]))!=a.effect_key:raise ValueError("receipt target mismatch")
            if k=="effect":
                if d["operation"]!=a.operation or d["content"] is not None and (type(d["content"]) is not str or len(d["content"])>4096):
                    raise ValueError("effect operation or content mismatch")
            elif a.operation!="ask_user" or d["channel"]!="synthetic_inbox" or type(d["declined"]) is not bool or type(d["question"]) is not str or len(d["question"])>4096 or d["response"] is not None and (type(d["response"]) is not str or len(d["response"])>4096):
                raise ValueError("invalid synthetic message receipt")
        elif k in ("observation","episode","feedback","concern","admission"):
            try:obj=decode(k,d)
            except (TypeError,ValueError,KeyError) as exc:raise ValueError("invalid typed frame") from exc
            if (obj.opportunity.scope if k=="admission" else getattr(obj,"scope",None))!=s:raise ValueError("typed frame scope mismatch")
        elif k in ("allow","revoke"):
            if set(d)!={"ref"} or not self._label(d["ref"]):raise ValueError("invalid reference control")
        elif k=="grant":
            if set(d)!={"goal","operations"} or not self._label(d["goal"]) or type(d["operations"]) is not list or not all(self._label(x) for x in d["operations"]):raise ValueError("invalid grant")
        # Tick is a disposable host trace, bounded by journal capacity only.
    def checkpoint(self):
        if self.poisoned:raise ValueError("journal poisoned; no trusted checkpoint")
        previous="0"*64
        for index,r in enumerate(self._rows):
            if r["seq"]!=index or r["prev"]!=previous:raise ValueError("internal frame chain changed")
            previous=sha256(enc(r)).hexdigest()
        if previous!=self._last:raise ValueError("internal frame digest changed")
        self.action_state()
        return Checkpoint(len(self._rows),self._last)
    def action_state(self):
        scopes={r["scope"] for r in self._rows if r["kind"]=="action"}
        out={}
        for scope in scopes:
            actions=[decode("action",r["data"]) for r in self._rows if r["kind"]=="action" and r["scope"]==scope]
            if any(a.scope!=scope for a in actions):raise ValueError("action scope mismatch")
            out[scope]=_journal_state(actions)
        return out
    def add(self,kind,scope,data):
        if not self.writable or self.fd is None or self.poisoned:raise ValueError("journal not writable")
        self._identity()
        # Reject malformed candidate rows before touching file or poisoning state.
        data=json.loads(enc(data),object_pairs_hook=_strict)
        row=dict(seq=len(self._rows),prev=self._last,kind=kind,scope=scope,data=data)
        self.validate(row)
        digest=sha256(enc(row)).hexdigest();wire=enc(dict(row,digest=digest))+b"\n"
        if self._size+len(wire)>LIMIT:raise ValueError("journal capacity")
        try:
            if os.write(self.fd,wire)!=len(wire):raise OSError("partial journal write")
            os.fsync(self.fd)
        except BaseException:
            self.poisoned=True
            raise
        self._rows.append(row);self._last=digest;self._size+=len(wire)
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None
        if self.rootfd is not None:os.close(self.rootfd);self.rootfd=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
