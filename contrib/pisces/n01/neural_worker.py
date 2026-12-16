"""Offline Qwen inference behind the normal Pisces controller. No control or tools.

A synchronous pipe is private to the running model, like a function call.
It carries only the bounded request the controller is already committing.
The controller owns the only durable record and all authority.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event
import time

from PIL import Image
from safetensors.torch import load,save
import torch

from . import accelerator,backbone,neural_view,temporal_detail,vantage
from .conjecture import canonical,digest
from .physiology import Cost


LIMIT = 9*1024*1024


def decode_state(desc,raw):
    if len(raw)>2*1024*1024:
        raise ValueError("reduce memory size")
    code = load(raw)["code"]
    state = neural_view.Imprint(desc["key"],desc["source"],desc["revision"],tuple(desc["grid"]),
                                code,desc["seal"])
    if desc!=state.descriptor():
        raise ValueError("different memory binding")
    return state


def compress(state):
    return save(dict(code=state.validate().code.contiguous()))


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def un64(encoded):
    return base64.b64decode(encoded,validate=True)


def restore(request):
    return [decode_state(item["desc"],un64(item["value"])) for item in request.get("read",[])]


class Worker:
    def __init__(self,root,device="cpu",halt=None,*,release=None):
        self.release = release
        self.installed = None
        self.partial = None
        self.root = root
        self.device = device
        self.halt = halt or Event()
        self.vision = None
        self.info = None

    def load(self):
        from .weights import listing
        from chapter_weights import verify
        start = time.monotonic()
        if self.device!="cpu" and not torch.cuda.is_available():
            raise RuntimeError("requested accelerator unavailable")
        meta = json.loads((self.root/"upstream.json").read_bytes())
        for name,length,alg,expected in listing("4B",meta):
            if name.endswith(".safetensors"):
                verify(self.root/name,length,alg,expected)
        verified = time.monotonic()
        processor,model,spec = backbone.load(self.root,device=self.device,threads=3)
        self.vision = neural_view.Vision(processor,model,spec["revision"])
        embeddings = model.get_input_embeddings().weight
        self.info = dict(model=spec["model"],revision=spec["revision"],hashes=spec["expected_sha256"],
                         parameter_devices=sorted(set(str(p.device) for p in model.parameters())),
                         embedding=str(embeddings.device),dtype=str(embeddings.dtype),
                         parameters=spec["model_parameters"],trainable=spec["trainable"],
                         accelerator=torch.cuda.get_device_name() if embeddings.is_cuda else None,
                         load_s=time.monotonic()-verified,verify_s=verified-start,
                         process=os.getpid(),torch=spec["torch"],transformers=spec["transformers"])
        if self.release:
            from .middle_service import Installed
            try:
                self.installed = Installed(self,*self.release[:2],spec)
            except Exception:
                self.vision = self.info = None
                raise
            self.info.update(middle=self.installed.version,matrix=self.installed.matrix,
                             switch_s=self.installed.seconds)

    def execute(self,request):
        if self.vision is None:
            self.load()
        vision = self.vision
        if request["revision"]!=vision.revision:
            raise ValueError("unregistered backbone")
        command = request["op"]
        if command=="associate":
            from .associative import encode
            return encode(self,request)
        if command=="plan":
            self.partial = None
            if self.installed or request.get("middle"):
                from . import middle_service
                if not self.installed or not request.get("middle"):
                    raise ValueError("unavailable pinned middle reader")
                return middle_service.generate(self,request,restore(request))
            from . import deliberation
            return deliberation.run(self,request,restore(request) if request.get('thinking') else ())
        if command=="ready":
            return self.info
        if command=="meaning":
            from . import daily_adapter,experience_meaning as em
            view = request["frame"]
            if em.request(vision.revision,view)!=dict((k,v) for k,v in request.items() if k!="frame"):
                raise ValueError("unbound semantic observation")
            vector,n = em.evidence(vision,view)
            return dict(meaning=daily_adapter.code(vector),tokens=[n,0],context=digest(em.QUERY),
                        target=em.TARGET,pixels=[view["view"]],input_device=str(vision.model.device),
                        output_device=str(vector.device))
        if command=="encode":
            w,h = request["shape"]
            if (not 1<=w<=2048 or not 1<=h<=2048 or w*h>200000):
                raise ValueError("visual working set too large")
            raw = un64(request["rgb"])
            if len(raw)!=w*h*3:
                raise ValueError("incomplete field")
            image = Image.frombytes("RGB",(w,h),raw)
            item, = vision.encode([(request["key"],request["source"])],[image])
            return dict(desc=item.descriptor(),value=b64(compress(item)))
        if command=="write":
            point = request["point"]
            crop = request["crop"]
            raw = temporal_detail.focus(crop,request["shape"])
            from hashlib import sha256
            if sha256(raw).hexdigest()!=point["key"] or crop["rect"]!=point["rect"]:
                raise ValueError("view reference mismatch")
            w,h = crop["rect"][2:]
            image = Image.frombytes("RGB",(w,h),raw).resize((2*w,2*h),Image.Resampling.LANCZOS)
            item, = vision.encode([(point["track"],point["uid"])],[image])
            return dict(desc=item.descriptor(),value=b64(compress(item)))
        prior = restore(request)
        prompt = request["prompt"]
        if command=="rank":
            choices = request["symbols"]
            return vision.rank(prior,prompt,choices)
        if command=="read":
            if not prior:
                raise ValueError("visual memory required")
            return vision.read(prior,prompt,limit=request["limit"])
        if command=="reflect":
            if prior:
                raise ValueError("unexpected evidence")
            return vantage.receive(vision.processor,vision.model,prompt,limit=request["limit"])
        raise ValueError("unknown inference")


    @torch.inference_mode()
    def plan(self,request):
        from .duplex_worker import Boundary
        from . import decoding
        from transformers import StoppingCriteria
        vision = self.vision
        model = vision.model
        text = request["prompt"]
        items = restore(request)
        limit = request["limit"]
        if (type(limit)!=int or not 32<=limit<=1536 or not 1<=len(text)<=15000 or "<|" in text):
            raise ValueError("invalid generation allowance")
        backbone.reset(model)
        started = time.monotonic()
        feed = request.get('_continuation')
        if feed is None:
            feed = (vision.expand(items,text,limit=8192) if items else
                    backbone.prompt(vision.processor,text).to(model.device))
        n = feed["input_ids"].size(1)
        if request.get('_continuation') is not None:
            from .deliberation import CONTINUATION
            bound = CONTINUATION
        else:
            bound = 8192
        if n>bound:
            raise ValueError("narrow working set")
        first = []
        halt = self.halt
        session = request.get("_session")
        if session:
            session.prefill(feed,"answer")
        class Meter(StoppingCriteria):
            def __call__(self,ids,scores,**kwargs):
                if session:
                    session.sample(ids)
                if not first:
                    first.append(time.monotonic())
                return halt.is_set()
        boundary = Boundary(halt,None,None)
        handles = [m.register_forward_pre_hook(boundary) for m in model.model.language_model.layers]
        try:
            begin = time.monotonic()
            number = request["seed"] if "seed" in request else decoding.seed()
            sampling = decoding.profile(number,request.get("_continuation") is not None)
            schema = request.get("answer_schema")
            output = {}
            extra = {}
            mask = None
            if schema is not None:
                output["answer_format"] = decoding.format_binding(schema)
                mask = decoding.AnswerMask(self,n,schema)
                extra = mask.generation()
            result = decoding.generate(model,feed,sampling["answer"],max_new_tokens=limit,num_beams=1,
                     use_cache=True,pad_token_id=vision.processor.tokenizer.pad_token_id,
                     stopping_criteria=[Meter()],**extra)
            if halt.is_set():
                raise InterruptedError
            out = result[0,n:]
            ended = time.monotonic()
            tok = vision.processor.tokenizer
            emitted = out.tolist()
            offset,answer = decoding.answer(tok,emitted,mask)
            if offset and request.get("_observe_prefix") is not None:
                request["_observe_prefix"](tok.decode(emitted[:offset],skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False))
            truncated = not mask.closed(emitted) if mask else out.numel()>=limit
            if session:
                session.done(emitted,closed=not truncated,answer_start=offset)
            return dict(answer=answer,tokens=[n,out.numel()],truncated=truncated,
                        answer_start=offset,**output,
                        sampling=sampling,
                        context=digest(text),imprints=[x.seal for x in items],
                        input_device=str(feed["input_ids"].device),output_device=str(out.device),
                        prepare_s=begin-started,first_s=first[0]-begin if first else None,
                        generation_s=ended-begin)
        finally:
            for hook in handles:
                hook.remove()
            backbone.reset(model)


def serve(root,device,release=None):
    halt = Event()
    signal.signal(signal.SIGUSR1,lambda *_:halt.set())
    worker = Worker(root,device,halt,release=release)
    for line in sys.stdin.buffer:
        if len(line)>LIMIT or not line.endswith(b"\n"):
            break
        cost = Cost.start()
        halt.clear()
        received = time.time_ns()//1000
        cold = worker.vision is None
        try:
            request = json.loads(line)
            result = dict(value=worker.execute(request))
        except Exception as ex:
            result = dict(error="interrupted" if halt.is_set() else type(ex).__name__)
            if worker.partial:
                result["native_partial"],worker.partial = worker.partial,None
            if isinstance(ex,(RuntimeError,ValueError)) and str(ex) in (
                    "requested accelerator unavailable","narrow working set","invalid generation allowance"):
                result["cause"] = str(ex)
        result.update(received=received,ended=time.time_ns()//1000,cold=cold)
        if worker.info is not None:
            result.update(device=worker.info["embedding"],worker=worker.info["process"])
            if cold:
                result["service"] = worker.info
        result.update(cost=cost.until_now().__dict__,peak=backbone.resources()["max_process_rss_kib"])
        print(canonical(result),flush=True)


class Channel:
    """One in-flight operation. Stopping a controller always stops its worker."""
    def __init__(self,model,device="cpu",endpoint=None,*,release=None,middle_service=None):
        if release and (device!="cpu" or endpoint):
            raise ValueError("this middle release requires its measured local owner")
        self.release = release
        self.root = model
        self.device = device
        if middle_service is not None and not release:
            raise ValueError("unbound N04 accelerator")
        self.middle_service = middle_service
        self.endpoint = middle_service or endpoint
        self.remote = False
        self.halt = Event()
        self.child = None
        self.job = None
        self.pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="neural-inference")
        self.start = None

    def send(self,data,views=()):
        if self.job is not None:
            raise ValueError("finish the pending inference")
        self.remote = False
        if data["op"]=="plan" and bool(self.release)!=bool(data.get("middle")):
            raise ValueError("cannot route across service versions")
        if data["op"]=="plan" and self.middle_service and accelerator.enabled(self.middle_service):
            from . import middle_transport
            if middle_transport.permitted(data):
                self.halt.clear()
                self.remote = True
                self.start = time.monotonic()
                self.job = self.pool.submit(middle_transport.exchange,self.middle_service,
                                            data,self.halt,self.release,self.root)
                return
        if (not self.release and data["op"] in ("plan","meaning") and accelerator.enabled(self.endpoint)
                and not accelerator.SENSITIVE.search(data["prompt"])):
            self.halt.clear()
            self.remote = True
            self.start = time.monotonic()
            self.job = self.pool.submit(accelerator.exchange,self.endpoint,data,views,self.halt)
            return
        if data.get('thinking') and not self.release:
            raise ValueError('deliberation requires attached accelerator')
        if data["op"]=="plan" and any("projection" in v for v in data["read"]):
            # An endpoint disappeared between sampling and submission.
            # A future local plan needs real local encoding of a fresh view.
            raise ValueError("projection service no longer attached")
        if data["op"]=="meaning":
            view, = views
            data = dict(data,frame=view)
        payload = (canonical(data)+"\n").encode()
        if len(payload)>LIMIT:
            raise ValueError("narrow the workset")
        self.start = time.monotonic()
        if self.child is None or self.child.poll() is not None:
            profile = Path(__file__).resolve().parents[1]
            env = {k:v for k,v in os.environ.items() if k in (
                   "PATH","LANG","LC_ALL","PYTHONPATH","LD_LIBRARY_PATH","HF_HOME","VIRTUAL_ENV")}
            env.update(TRANSFORMERS_OFFLINE="1",HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                       TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",
                       OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="3",MKL_NUM_THREADS="3")
            self.child = subprocess.Popen(
                [sys.executable,"-B","-m","n01.neural_worker",str(self.root),self.device,
                 *([str(v) for v in self.release] if self.release else [])],cwd=profile,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env)
        self.job = self.pool.submit(self.exchange,self.child,payload)

    @staticmethod
    def exchange(child,payload):
        child.stdin.write(payload)
        child.stdin.flush()
        raw = child.stdout.readline(LIMIT)
        if not raw.endswith(b"\n"):
            raise EOFError("language worker stopped")
        return json.loads(raw)

    def collect(self):
        if self.job is None or not self.job.done():
            return None
        task,self.job = self.job,None
        try:
            report = task.result()
        except (OSError,ValueError,EOFError) as ex:
            report = dict(error=type(ex).__name__,cost=None)
        report["wall"] = time.monotonic()-self.start
        return report

    def drain(self,seconds):
        from concurrent.futures import wait
        if self.job is not None:
            wait([self.job],timeout=seconds)
        return self.collect()

    def cancel(self):
        child,self.child = self.child,None
        if child is None:
            return
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if self.job is not None:
            try:
                self.job.result(timeout=5)
            except (OSError,ValueError,EOFError):
                pass
            self.job = None
        child.stdin.close()
        child.stdout.close()

    def interrupt(self):
        if self.remote and self.job is not None:
            self.halt.set()
            return
        if self.child and self.child.poll() is None and self.job is not None:
            try:
                self.child.send_signal(signal.SIGUSR1)
            except ProcessLookupError:
                pass

    def close(self):
        self.halt.set()
        self.cancel()
        self.pool.shutdown(wait=True)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv) not in (2,3,5,6):
        raise SystemExit("incomplete model binding")
    serve(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "cpu",
          (Path(sys.argv[3]),*sys.argv[4:]) if len(sys.argv)>=5 else None)
