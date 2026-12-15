"""Frozen, offline feature extractors. Never hold a controller or a device.

BEATs iter3+ AS2M cpt2 inference equations follow Microsoft UNILM (MIT),
commit 31c5b904. Only this one checkpoint layout is supported. Use the
checkpoint's class-to-MID map, not the numeric row order of AudioSet.
"""
from dataclasses import dataclass
import csv
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .av_assets import files, RATE


@dataclass(frozen=True)
class Patches:
    vectors: torch.Tensor                 # H x W x D
    weights: torch.Tensor                 # genuine fraction of each patch
    size: tuple[int,int]                  # excluding padding
    rect: tuple[int,int,int,int]           # native x, y, width, height

    def pool(self):
        return F.normalize((self.vectors*self.weights[...,None]).sum((0,1)),dim=0)

    def centers(self):
        """Centroids of valid image areas, in source pixels, never padding."""
        axes = []
        for n,start,span in zip(self.size,self.rect[:2],self.rect[2:]):
            a = torch.arange(0,n,14,device=self.vectors.device)
            axes.append(start+(a+(a+14).clamp_max(n))*(.5*span/n))
        return torch.stack(torch.meshgrid(*axes,indexing="xy"),-1)


class DINO:
    def __init__(self,root,device="cpu"):
        from transformers import Dinov2Config,Dinov2Model
        from safetensors.torch import load_file
        src = files(root,{"dino"})
        config = Dinov2Config.from_json_file(src["config.json"])
        self.device = torch.device(device)
        self.net = Dinov2Model(config)
        self.net.load_state_dict(load_file(src["model.safetensors"]),strict=True)
        self.net.to(self.device).eval().requires_grad_(False)
        self.mean = torch.tensor([.485,.456,.406],device=self.device)
        self.scale = torch.tensor([.229,.224,.225],device=self.device)

    @torch.inference_mode()
    def __call__(self,image,rect=None,limit=(448,294)):
        rect = tuple(rect or (0,0,*image.size))
        x,y,w,h = rect
        if (w,h)!=image.size or min(x,y)<0 or min(w,h,*limit)<1 or max(limit)>768:
            raise ValueError("unregistered local pixels")
        image = image.convert("RGB")
        image.thumbnail(limit,Image.Resampling.LANCZOS)
        a,b = image.size
        px = torch.from_numpy(np.asarray(image).copy()).to(self.device)
        data = ((px.float()/255.-self.mean)/self.scale).permute(2,0,1)
        batch = F.pad(data,(0,(-a)%14,0,(-b)%14))[None]
        rows,cols = batch.shape[-2]//14,batch.shape[-1]//14
        yvalid,xvalid = [(side-torch.arange(0,side,14,device=self.device)).clamp_max(14)
                         for side in (b,a)]
        coverage = yvalid[:,None]*xvalid[None,:]/196.
        patches = self.net(pixel_values=batch).last_hidden_state[0,1:].float()
        return Patches(patches.reshape(rows,cols,384),coverage,(a,b),rect)


class BEATs:
    """One mono 16 kHz window in, unpooled time × mel tokens and trained logits out."""
    def __init__(self,root,device="cpu"):
        src = files(root,{"as2","labels.csv"})
        path = next(v for k,v in src.items() if k.endswith(".pt"))
        model = torch.load(path,weights_only=True,map_location=device)
        self.w = model["model"]
        self.device = torch.device(device)
        with src["labels.csv"].open(encoding="utf-8") as f:
            names = {r["mid"]:r["display_name"] for r in csv.DictReader(f)}
        self.labels = [(mid,names[mid]) for mid in (model["label_dict"][i] for i in range(527))]
        # Fixed Kaldi framing for this checkpoint. Keep its zero-energy
        # filter at bin 3. Moving the bank to avoid it changes the model.
        self.window = torch.hann_window(400,periodic=False).pow(.85).to(self.device)
        hz = torch.arange(256)*(RATE/512)
        mel = 1127*(1+hz/700).log()
        low,high = (1127*math.log(1+f/700) for f in (20,8000))
        edges = low+torch.arange(130)[:,None]*((high-low)/129)
        slopes = (mel-edges[:-1])/edges.diff(dim=0)
        self.bands = F.pad(torch.minimum(slopes[:-1],(edges[2:]-mel)/
                              (edges[2:]-edges[1:-1])).clamp_min(0),(0,1)).to(self.device)
        v = self.w["encoder.pos_conv.0.weight_v"]
        self.conv = v*(self.w["encoder.pos_conv.0.weight_g"]/torch.linalg.vector_norm(
            v,dim=(0,1),keepdim=True))

    def fbank(self,wave):
        if wave.ndim!=1 or not 2800<=len(wave)<=RATE*3 or wave.dtype!=np.int16:
            raise ValueError("one bounded PCM16 window required")
        frames = torch.tensor(wave,dtype=torch.float32,device=self.device).unfold(0,400,160)
        centered = frames-frames.mean(-1,keepdim=True)
        emphasized = centered-.97*torch.cat((centered[:,:1],centered[:,:-1]),1)
        power = torch.fft.rfft(emphasized*self.window,n=512).abs().square()
        energy = (power@self.bands.T).clamp_min(torch.finfo(power.dtype).eps)
        return (energy.log()-15.41663)/(2*6.55582)

    @torch.inference_mode()
    def encode(self,features):
        weights = self.w

        def linear(x,k):
            return F.linear(x,weights[k+".weight"],weights[k+".bias"])

        def norm(x,k):
            return F.layer_norm(x,(x.shape[-1],),weights[k+".weight"],weights[k+".bias"])

        patch = F.conv2d(features[None,None],weights["patch_embedding.weight"],stride=16)
        x = linear(norm(patch.flatten(2).transpose(1,2),"layer_norm"),"post_extract_proj")
        pos = F.conv1d(x.transpose(1,2),self.conv,weights["encoder.pos_conv.0.bias"],
                       padding=64,groups=16)[...,:x.shape[1]]
        x = norm(x+F.gelu(pos.transpose(1,2)),"encoder.layer_norm")
        n = x.shape[1]
        i = torch.arange(n,device=x.device)
        offset = i[None,:]-i[:,None]
        distance = offset.abs()
        far = (80*torch.log10(distance.clamp_min(80).float()/80)).long()+80
        buckets = (offset>0).long()*160+torch.where(distance<80,distance,far.clamp_max(159))
        table = weights["encoder.layers.0.self_attn.relative_attention_bias.weight"]
        bias = table[buckets].permute(2,0,1)[None]
        alpha = 24**.25
        for depth in range(12):
            prefix = "encoder.layers."+str(depth)+"."
            att = prefix+"self_attn."
            q,k,v = [linear(x,att+a+"_proj").view(1,n,12,64).transpose(1,2) for a in "qkv"]
            ga,gb = linear(q,att+"grep_linear").view(1,12,n,2,4).sum(-1).sigmoid().chunk(2,-1)
            gate = 2+ga*(gb*weights[att+"grep_a"]-1)
            context = F.scaled_dot_product_attention(q,k,v,attn_mask=gate*bias)
            out = linear(context.transpose(1,2).reshape(1,n,768),att+"out_proj")
            x = norm(alpha*x+out,prefix+"self_attn_layer_norm")
            ff = linear(F.gelu(linear(x,prefix+"fc1")),prefix+"fc2")
            x = norm(alpha*x+ff,prefix+"final_layer_norm")
        logits = linear(x,"predictor").mean(1)[0]
        return x.reshape(*patch.shape[-2:],768),logits

    def __call__(self,wave):
        tokens,logits = self.encode(self.fbank(wave))
        values,indices = logits.sigmoid().topk(4)
        candidates = [dict(mid=self.labels[k][0],label=self.labels[k][1],score=round(float(s),5))
                      for k,s in zip(indices.tolist(),values.tolist())]
        return tokens,candidates
