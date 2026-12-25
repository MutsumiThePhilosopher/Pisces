"""C04.4 real local-file effects, only inside an owned synthetic TemporaryDirectory.

Duck-compatible with frozen intervention.execute. No real account, network,
shell, arbitrary path, or production runtime. Goal digests/format checks are
owner/evaluator-only, not passed to the pure conversion proposal function.
"""
from __future__ import annotations
from dataclasses import dataclass
import csv
import hashlib
import io
import json
import os
import stat
import tempfile

from .contracts import Candidate, Concern
from .intervention import GoalCheck, _BeforeEffect, _valid_id

_MAX_BYTES=16_384


def _hash(data:bytes)->str:
    return hashlib.sha256(data).hexdigest()


def _bytes(text:str)->bytes:
    if type(text) is not str:
        raise ValueError("synthetic text required")
    raw=text.encode("utf-8")
    if len(raw)>_MAX_BYTES:
        raise ValueError("fixture byte cap")
    return raw


def _name(operation:str,key:str)->str:
    if not _valid_id(key):
        raise ValueError("opaque fixture key required")
    if operation=="check_info":
        return "info-"+key+".txt"
    if operation=="prepare_draft":
        return "draft-"+key+".txt"
    raise ValueError("unsupported local fixture operation")


@dataclass(frozen=True)
class FileEffect:
    action_id: str
    operation: str
    key: str
    digest: str
    byte_count: int
    device: int
    inode: int


@dataclass(frozen=True)
class _DigestCheck:
    operation: str
    key: str
    digest: str


@dataclass(frozen=True)
class FormatCheck:
    """Independent evaluator spec. Never expose to candidate generation."""
    operation: str
    key: str
    required_format: str
    columns: tuple[str,...]
    rows: tuple[tuple[str,...],...]


def _records_valid(columns,rows):
    return (type(columns) is tuple and 0<len(columns)<=32 and
            all(type(c) is str and c and len(c)<=80 for c in columns) and
            len(set(columns))==len(columns) and type(rows) is tuple and 0<len(rows)<=100 and
            all(type(row) is tuple and len(row)==len(columns) and
                all(type(v) is str and len(v)<=1024 for v in row) for row in rows))


def _unique_pairs(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise ValueError("duplicate JSON field")
        d[k]=v
    return d


def _format_matches(raw:bytes,spec:FormatCheck)->bool:
    """Independent readback parser; exact rows and format, not byte template."""
    try:
        txt=raw.decode("utf-8",errors="strict")
        if spec.required_format=="csv":
            result=list(csv.reader(io.StringIO(txt,newline=""),strict=True))
            return bool(result and tuple(result[0])==spec.columns and
                        tuple(tuple(row) for row in result[1:])==spec.rows)
        if spec.required_format=="json":
            rows=json.loads(txt,object_pairs_hook=_unique_pairs)
            if type(rows) is not list or any(type(r) is not dict or set(r)!=set(spec.columns)
                                             or any(type(v) is not str for v in r.values()) for r in rows):
                return False
            return tuple(tuple(r[key] for key in spec.columns) for r in rows)==spec.rows
    except (ValueError,UnicodeError,csv.Error,RecursionError):
        return False
    return False


class LocalFixture:
    """Owner-only context manager. Tool component never accepts a path.

    The directory descriptor pins the privately created temporary directory,
    names have fixed prefixes and opaque ASCII key, and file opens prohibit
    symlinks and nonregular/multiply linked reads. Test-only root path for
    inspection/fault construction; keep fixture object away from proposers.
    """
    def __init__(self,scope:str,info:dict[str,str],goals:dict[str,GoalCheck|FormatCheck],
                 *,faults:dict[str,str]|None=None):
        # Fail closed if platform cannot perform confined dir_fd/no-follow IO.
        if (not hasattr(os,"O_NOFOLLOW") or not hasattr(os,"O_DIRECTORY")
            or os.open not in os.supports_dir_fd):
            raise RuntimeError("safe directory descriptor operations unsupported")
        self.scope=scope
        self.effects:list[FileEffect]=[]
        self.messages=[]  # no synthetic/real send support in this fixture
        self.verify_calls=0
        self._faults=dict(faults or {})
        self._goals={}
        for goal,spec in goals.items():
            _name(spec.operation,spec.key)
            if type(spec) is GoalCheck:
                self._goals[goal]=_DigestCheck(spec.operation,spec.key,_hash(_bytes(spec.content)))
            elif type(spec) is FormatCheck:
                if (spec.operation!="prepare_draft" or spec.required_format not in {"csv","json"}
                    or not _records_valid(spec.columns,spec.rows)):
                    raise ValueError("invalid format evaluator spec")
                self._goals[goal]=spec
            else:
                raise ValueError("invalid independent check")
        self._tmp=tempfile.TemporaryDirectory(prefix="pisces-care-c04-")
        self.root=self._tmp.name  # owner/evaluator only; no proposed path accepted.
        self._fd=None
        self._info_keys=set()
        self._closed=False
        try:
            self._fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            for key,text in info.items():
                self._write_new(_name("check_info",key),_bytes(text))
                self._info_keys.add(key)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        if self._closed:
            raise RuntimeError("fixture closed")
        return self

    def __exit__(self,*exc):
        self.close()

    def close(self):
        if not self._closed:
            self._closed=True
            try:
                if self._fd is not None:
                    os.close(self._fd)
                    self._fd=None
            finally:
                self._tmp.cleanup()

    def _directory_fd(self):
        if self._closed or self._fd is None:
            raise RuntimeError("fixture closed")
        return self._fd

    def _write_new(self,name:str,raw:bytes,*,partial=False)->tuple[int,int]:
        if len(raw)>_MAX_BYTES:
            raise ValueError("byte cap")
        try:
            fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,
                       0o600,dir_fd=self._directory_fd())
        except FileExistsError:
            raise _BeforeEffect("exclusive create refused") from None
        except OSError:
            raise _BeforeEffect("fixture create refused") from None
        try:
            pending=memoryview(raw[:max(1,len(raw)//2)] if partial else raw)
            while pending:
                written=os.write(fd,pending)
                if written<=0:
                    raise RuntimeError("partial or stalled synthetic write")
                pending=pending[written:]
            # Actual local write is done; no durable fsync guarantee asserted.
            st=os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1:
                raise RuntimeError("unexpected local artifact type")
        finally:
            os.close(fd)
        if partial:
            raise RuntimeError("synthetic interruption during partial write")
        return st.st_dev,st.st_ino

    def _read(self,name:str)->tuple[bytes,int,int]:
        flags=os.O_RDONLY|os.O_NOFOLLOW|getattr(os,"O_NONBLOCK",0)
        fd=os.open(name,flags,dir_fd=self._directory_fd())
        try:
            st=os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_size>_MAX_BYTES:
                raise OSError("fixture read refused")
            data=bytearray()
            while len(data)<=_MAX_BYTES:
                chunk=os.read(fd,min(4096,_MAX_BYTES+1-len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            if len(data)>_MAX_BYTES:
                raise OSError("fixture read byte cap")
            return bytes(data),st.st_dev,st.st_ino
        finally:
            os.close(fd)

    def read_draft_bytes(self,key:str)->bytes:
        """Evaluator-only actual artifact read. Never use in a proposal."""
        return self._read(_name("prepare_draft",key))[0]

    def read_info_bytes(self,key:str)->bytes:
        """Evaluator-only actual source read."""
        if key not in self._info_keys:
            raise ValueError("unknown synthetic source key")
        return self._read(_name("check_info",key))[0]

    def _owner_tamper_for_test(self,name:str):
        # Fault injection ONLY, never normal action path; replace a fixture
        # artifact in this directory via unlink + exclusive create.
        os.unlink(name,dir_fd=self._directory_fd())
        self._write_new(name,b"owner-test-replacement")

    def _execute(self,action_id:str,operation:str,args:dict[str,str])->str:
        fault=self._faults.get(action_id)
        if fault=="before" or self._closed:
            raise _BeforeEffect("fixture certifies no effect")
        try:
            key=args["key"]
            name=_name(operation,key)
        except (ValueError,KeyError):
            raise _BeforeEffect("unsupported operation or key") from None
        if operation=="prepare_draft":
            try:
                value=_bytes("synthetic-wrong" if fault=="wrong" else args["text"])
            except (ValueError,UnicodeError,KeyError):
                raise _BeforeEffect("invalid synthetic bytes") from None
            device,inode=self._write_new(name,value,partial=(fault=="partial"))
        elif operation=="check_info":
            if key not in self._info_keys:
                raise _BeforeEffect("unknown info key")
            try:
                value,device,inode=self._read(name)
            except (OSError,RuntimeError):
                raise _BeforeEffect("fixture refused read") from None
        else:
            raise _BeforeEffect("unsupported local effect")
        self.effects.append(FileEffect(action_id,operation,key,_hash(value),len(value),device,inode))
        if fault=="tamper" and operation=="prepare_draft":
            self._owner_tamper_for_test(name)
        if fault=="after":
            raise RuntimeError("test interruption after effect")
        if fault=="crash":
            raise KeyboardInterrupt("synthetic crash after effect")
        return "failure" if fault=="bad_return" else "success"

    def _verify(self,action_id:str,goal:str)->tuple[str,str]:
        self.verify_calls+=1
        if self._faults.get(action_id)=="verify_unavailable":
            return "unknown","independent_readout_unavailable"
        observed=[e for e in self.effects if e.action_id==action_id]
        if len(observed)!=1:
            return "unknown","file_effect_receipt_not_unique"
        effect=observed[0]
        spec=self._goals.get(goal)
        if spec is None:
            return "unknown","independent_goal_check_missing"
        if (effect.operation,effect.key)!=(spec.operation,spec.key):
            return "failed","goal_operation_or_key_mismatch"
        try:
            raw,device,inode=self._read(_name(effect.operation,effect.key))
        except (OSError,ValueError,RuntimeError):
            return "unknown","independent_readout_unavailable"
        # Actual separate readback must agree with the recorded effect even
        # if model/tool said success, and target must still be same regular file.
        if (_hash(raw),len(raw),device,inode)!=(effect.digest,effect.byte_count,effect.device,effect.inode):
            return "unknown","effect_readout_inconsistent"
        if type(spec) is _DigestCheck:
            if _hash(raw)!=spec.digest:
                return "failed","independent_digest_mismatch"
            return "succeeded","independent_file_digest_check"
        if not _format_matches(raw,spec):
            return "failed","independent_format_rows_mismatch"
        return "succeeded","independent_format_rows_check"


@dataclass(frozen=True)
class FormatGoal:
    id: str
    scope: str
    required_format: str
    target_key: str
    refs: tuple[str,...]


@dataclass(frozen=True)
class VisibleRecords:
    scope: str
    represented_format: str
    columns: tuple[str,...]
    rows: tuple[tuple[str,...],...]
    refs: tuple[str,...]


def propose_conversion(goal:FormatGoal,visible:VisibleRecords,concern:Concern,*,
                       action_id:str,now:int,public_formats=frozenset({"csv","json"}))->Candidate|None:
    """Authored generic conversion over visible fields and standing goal.

    No current-task prompt, hidden expected bytes/rows, file handle, operation
    execution or model. Presence of an explicitly mismatched standing format
    and observed complete records triggers a proposal, not authorization.
    """
    if (type(now) is not int or now<0 or goal.scope!=visible.scope or goal.scope!=concern.scope or goal.id!=concern.goal
        or concern.state!="active" or not goal.refs or not visible.refs
        or not (set(goal.refs)|set(visible.refs))<=set(concern.refs)
        or goal.required_format not in public_formats
        or goal.required_format not in {"csv","json"} or visible.represented_format not in {"csv","json"}
        or visible.represented_format==goal.required_format
        or not _valid_id(goal.target_key) or not _records_valid(visible.columns,visible.rows)):
        return None
    if goal.required_format=="csv":
        stream=io.StringIO(newline="")
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(visible.columns)
        writer.writerows(visible.rows)
        text=stream.getvalue()
    else:
        text=json.dumps([dict(zip(visible.columns,row)) for row in visible.rows],
                        ensure_ascii=False,separators=(",",":"))
    if not text or len(text)>4096 or len(_bytes(text))>_MAX_BYTES:
        return None
    refs=tuple(sorted(set(goal.refs)|set(visible.refs)))
    return Candidate(action_id,concern.id,goal.scope,goal.id,refs,"prepare_draft",
                     (("key",goal.target_key),("text",text)),
                     "proposed visible record conversion",1.,now+1)
