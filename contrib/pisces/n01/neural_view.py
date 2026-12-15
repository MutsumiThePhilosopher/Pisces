"""A bounded visual write and read for a frozen multimodal backbone.

Only the projected image tokens are retained. The reader has no route to
the camera, raw crop, caption, future question at write time or prior KV.
An imprint is a private neural observation. It is not a trusted statement.
"""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save
import torch

from . import backbone
from .conjecture import digest


VERSION = "projected-view/1"


def signature(t):
    return sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class Imprint:
    key: str
    source: str
    revision: str
    grid: tuple
    code: torch.Tensor
    seal: str

    def validate(self):
        t = self.code
        if (not self.key or not self.source or not self.revision
                or len(self.grid)!=3 or not all(type(x)==int and 1<=x<=128 for x in self.grid)
                or t.dtype!=torch.bfloat16 or t.ndim!=2 or t.requires_grad or
                not 1<=t.shape[0]<=256 or not 64<=t.shape[1]<=8192 or not torch.isfinite(t).all()
                or signature(t)!=self.seal):
            raise ValueError("invalid, stale or changed neural observation")
        return self

    def descriptor(self):
        self.validate()
        return dict(key=self.key,source=self.source,revision=self.revision,grid=list(self.grid),
                    shape=list(self.code.shape),bytes=self.code.numel()*self.code.element_size(),
                    seal=self.seal,version=VERSION)

    def persist(self,parent):
        desc = self.descriptor()
        where = Path(parent)
        if where.is_symlink() or where.stat().st_mode&0o077:
            raise PermissionError("private memory required")
        name = digest(desc)
        path = where/(name+".safetensors")
        if path.exists():
            recover(where,desc)
            return name
        data = save({"visual":self.code.detach().to("cpu").contiguous()},metadata={"id":name})
        with path.open("xb") as f:
            os.fchmod(f.fileno(),0o600)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return name


def recover(parent,desc):
    name = digest(desc)
    path = Path(parent)/(name+".safetensors")
    if path.is_symlink() or path.stat().st_mode&0o077 or not 0<path.stat().st_size<=5*1024*1024:
        raise ValueError("unexpected private visual state")
    with safe_open(str(path),framework="pt",device="cpu") as f:
        if f.metadata()!={"id":name} or f.keys()!=["visual"]:
            raise ValueError("unexpected state binding")
        state = f.get_tensor("visual").clone()
    item = Imprint(desc["key"],desc["source"],desc["revision"],tuple(desc["grid"]),state,desc["seal"])
    if item.descriptor()!=desc:
        raise ValueError("descriptor mismatch")
    return item


class Vision:
    def __init__(self,processor,model,revision):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("require a frozen visual writer")
        self.processor = processor
        self.model = model
        self.revision = revision
        self.merge = processor.image_processor.merge_size**2

    @torch.inference_mode()
    def encode(self,bindings,images):
        if not 1<=len(bindings)==len(images)<=6:
            raise ValueError("bounded real image set required")
        if any(w*h>200000 for w,h in (im.size for im in images)):
            raise ValueError("narrow the active field")
        backbone.reset(self.model)
        values = self.processor.image_processor(images=images,return_tensors="pt").to(self.model.device)
        grids = values["image_grid_thw"]
        if int(grids.prod(-1).sum())>len(images)*256*self.merge:
            raise ValueError("too many visual tokens")
        out = self.model.get_image_features(values["pixel_values"],grids,return_dict=True)
        result = []
        for (key,source),grid,tensor in zip(bindings,grids.tolist(),out.pooler_output,strict=True):
            code = tensor.detach().to(device="cpu",dtype=torch.bfloat16).contiguous().clone()
            result.append(Imprint(key,source,self.revision,tuple(grid),code,signature(code)).validate())
        backbone.reset(self.model)
        return result

    @torch.inference_mode()
    def expand(self,items,text,*,limit=2350,thinking=False):
        """Assemble multimodal positions using only the retained token grids."""
        if not 1<=len(items)<=4 or not 1<=len(text)<=2*limit or "<|" in text or limit>8192:
            raise ValueError("bounded token stream required")
        processor = self.processor
        query = [{"type":"image"} for _ in items]+[{"type":"text","text":text}]
        template = processor.apply_chat_template([{"role":"user","content":query}],tokenize=False,
                         add_generation_prompt=True,enable_thinking=thinking)
        segments = template.split(processor.image_token)
        if len(segments)!=len(items)+1:
            raise ValueError("unbound image slot")
        assembled = segments[0]
        for item,segment in zip(items,segments[1:]):
            item.validate()
            t,h,w = item.grid
            if item.revision!=self.revision or t*h*w!=item.code.size(0)*self.merge:
                raise ValueError("cross-version or malformed memory")
            assembled += processor.image_token*item.code.size(0)+segment
        tokenized = processor.tokenizer(assembled,return_tensors="pt",add_special_tokens=False)
        ids = tokenized["input_ids"].to(self.model.device)
        if not 8<=ids.size(1)<=limit:
            raise ValueError("reduce context")
        mask = ids.eq(processor.image_token_id)
        code = torch.cat([item.code for item in items]).to(self.model.device)
        vector = self.model.get_input_embeddings()(ids)
        if int(mask.sum())!=code.shape[0] or vector.size(-1)!=code.shape[1]:
            raise ValueError("unregistered visual grid")
        vector[mask] = code.to(vector.dtype)
        return dict(input_ids=ids,inputs_embeds=vector,mm_token_type_ids=mask.long(),
                    attention_mask=tokenized["attention_mask"].to(ids.device),
                    image_grid_thw=torch.tensor([item.grid for item in items],device=ids.device))

    @torch.inference_mode()
    def rank(self,items,text,symbols):
        """Score the available actions directly, without parsing untrusted tool calls."""
        if not 2<=len(symbols)<=12 or len(set(symbols))!=len(symbols):
            raise ValueError("need distinct action IDs")
        ids = backbone.choice_ids(self.processor.tokenizer,symbols)
        backbone.reset(self.model)
        if items:
            feed = self.expand(items,text)
            input_ids = feed.pop("input_ids")
            position,delta = self.model.model.get_rope_index(
                input_ids,image_grid_thw=feed["image_grid_thw"],
                attention_mask=feed["attention_mask"],mm_token_type_ids=feed["mm_token_type_ids"])
            self.model.model.rope_deltas = delta
            feed["position_ids"] = position
        else:
            if not 1<=len(text)<=4300 or "<|" in text:
                raise ValueError("bounded deliberation context required")
            feed = backbone.prompt(self.processor,text).to(self.model.device)
            input_ids = feed["input_ids"]
        if input_ids.size(1)>2350:
            raise ValueError("reduce the working set")
        output = self.model(**feed,use_cache=False,return_dict=True,logits_to_keep=1)
        logits = output.logits[0,-1,ids].float()
        if not torch.isfinite(logits).all():
            raise ValueError("invalid conditional action probabilities")
        backbone.reset(self.model)
        return dict(conditional=logits.softmax(0).tolist(),selected=int(logits.argmax()),
                    logits=logits.tolist(),tokens=input_ids.size(1),context=digest(text),
                    imprints=[v.seal for v in items])

    @torch.inference_mode()
    def read(self,items,text,limit=80):
        if not 4<=limit<=150:
            raise ValueError("bounded visual response required")
        backbone.reset(self.model)
        batch = self.expand(items,text)
        n = batch["input_ids"].size(1)
        result = self.model.generate(**batch,max_new_tokens=limit,do_sample=False,num_beams=1,
                                     use_cache=True,pad_token_id=self.processor.tokenizer.pad_token_id)
        out = result[0,n:]
        answer = self.processor.tokenizer.decode(out,skip_special_tokens=True)
        backbone.reset(self.model)
        return dict(answer=answer,tokens=[n,out.numel()],truncated=out.numel()>=limit,
                    prompt=text,model=self.revision,imprints=[x.descriptor() for x in items],
                    writer=backbone.file_id(__file__),version=VERSION)
