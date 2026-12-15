"""Bounded visual evidence from the ordinary sensor and actual view receipts."""
import base64
from hashlib import sha256
import json
import math
from PIL import Image
from PIL import ImageChops
import zlib

from . import sensory,temporal_detail,neural_worker as worker,av_pointer_view
from .conjecture import digest
from .trajectory import attachment,materialize,unpack


VERSION = "visual-state/2"
PIXELS = "reduced-pixels/1"


def pixel_block(img):
    if not (1<=img.width<=4096 and 1<=img.height<=2400):
        raise ValueError("invalid view size")
    raw = img.convert("RGB").tobytes()
    return dict(shape=list(img.size),rgb=worker.b64(zlib.compress(raw,2)),seal=sha256(raw).hexdigest())


def picture(block):
    w,h = block["shape"]
    if not (type(w)==type(h)==int and 1<=w<=4096 and 1<=h<=2400):
        raise ValueError("invalid image")
    raw = unpack(worker.un64(block["rgb"]),limit=w*h*3)
    if len(raw)!=w*h*3 or sha256(raw).hexdigest()!=block["seal"]:
        raise ValueError("view is incomplete")
    return Image.frombytes("RGB",(w,h),raw)


def region(img,box):
    if box is not None:
        x,y,w,h = box
        if x+w>img.width or y+h>img.height or min(x,y)<0 or min(w,h)<1:
            raise ValueError("请求范围超出原图")
        return img.crop((x,y,x+w,y+h))
    return img


def store(db,block):
    image = picture(block)
    raw = image.tobytes()
    parts = [attachment(db,raw[i:i+262144]) for i in range(0,len(raw),262144)]
    return dict(shape=block["shape"],seal=block["seal"],parts=parts)


def retrieve(db,record):
    raw = b"".join(materialize(db,key) for key in record["parts"])
    if sha256(raw).hexdigest()!=record["seal"]:
        raise ValueError("image reference is broken")
    return Image.frombytes("RGB",tuple(record["shape"]),raw)


def overview(log,id):
    scene = log.history.read("scene:"+id)
    if not scene:
        raise ValueError("此段没有新画面")
    r = log.db.execute("""SELECT json_extract(body,'$.payload') FROM audit WHERE kind='neural'
            AND json_extract(body,'$.exhibit.id')=?""",(scene.uid,)).fetchone()
    raw = json.loads(materialize(log.db,r[0]))[3]
    return Image.frombytes("RGB",(160,100),worker.un64(raw))


def active_view(log,id,box=None):
    record = log.read(id)
    if record.get("picture"):
        im = retrieve(log.db,record["picture"])
    elif record.get("canvas"):
        frame = sensory.locate(log,id)
        im = Image.frombytes("RGB",tuple(frame["shape"]),sensory.native_field(frame))
        if frame["canvas"]["sha256"]!=record["canvas"]["seal"]:
            raise ValueError("原始画面已改变")
    elif record.get("point") or record.get("focus") and id.startswith("situation:"):
        p = record.get("point") or record["focus"][-1]
        crop = sensory.resolve(log,p)
        packet = sensory.locate(log,p["uid"])
        im = Image.frombytes("RGB",tuple(crop["rect"][2:]),temporal_detail.focus(crop,packet["shape"]))
    elif record.get("summary") and record.get("screen"):
        im = overview(log,id)
    else:
        raise ValueError("此引用不含已保存的画面，请选择可用的观察引用")
    data = region(im,box)
    return dict(source=id,original=list(im.size),box=box,size=list(data.size),past=True),pixel_block(data)


def encoding(im,source,kind):
    im = im.convert("RGB")
    if im.width<=208 and im.height<=100:
        im = im.resize((2*im.width,2*im.height),Image.Resampling.LANCZOS)
    im.thumbnail((544,352),Image.Resampling.LANCZOS)
    rgb = im.tobytes()
    return dict(shape=list(im.size),key=kind,source=source,rgb=worker.b64(rgb),
                view=sha256(rgb).hexdigest())


def recheck(log,thread,image,receipt,uid):
    """Look at the same native location in a real result, never a predicted one."""
    from .av_regions import magnify
    result = receipt["result"]
    if (not thread or not thread.get("初次视野") or not thread.get("早先范围")
            or receipt["tool"] not in ("look","mouse","keys") or not result.get("current_at_capture")):
        return None
    x,y,w,h = thread["早先范围"]
    a,b,c,d = result["box"]
    if not (image.size==(c,d) and a<=x<x+w<=a+c and b<=y<y+h<=b+d):
        thread["所看局部像素核对"] = "本次画面没有完整覆盖先前位置"
        return None
    packet = sensory.locate(log,thread["初次视野"])
    if packet["shape"]!=result["shape"]:
        thread["所看局部像素核对"] = "屏幕尺寸已改变，旧位置待重新定位"
        return None
    original = Image.frombytes("RGB",tuple(packet["shape"]),sensory.native_field(packet))
    before = original.crop((x,y,x+w,y+h))
    current = image.crop((x-a,y-b,x+w-a,y+h-b))
    same = before.tobytes()==current.tobytes()
    thread["所看局部像素核对"] = ("图二与早先位置像素相同" if same
                               else "图二所在旧位置已有像素变化，需重新判断")
    out = encoding(magnify(current),uid,"check/"+"-".join(map(str,(x,y,w,h))))
    out["matched"] = same
    out["context"] = dict(rect=[x,y,w,h],when=result["observed"],shape=result["shape"])
    return out


def neighborhood(uid,image,result,focus):
    from .av_layout import edge_contacts,surround
    a,b,_,_ = result["box"]
    x,y,w,h = focus["rect"]
    box = surround(image,[x-a,y-b,w,h])
    if not box:
        return None
    x,y,w,h = box
    rect = [a+x,b+y,w,h]
    panel = image.crop((x,y,x+w,y+h))
    out = encoding(panel,uid,"surround/"+"-".join(map(str,rect)))
    out["context"] = dict(rect=rect,when=result["observed"],shape=result["shape"])
    out["context"]["contacts"] = edge_contacts(panel)
    return out


def windows(length,span):
    """Mild overlap so text near a boundary need not always be split."""
    if length<=span:
        return [0]
    count = max(1,math.ceil((length-span)/(.82*span)))
    return [round((length-span)*i/count) for i in range(count+1)]


def periphery(eye,at,visits,visual_state=None,revisit=None):
    """Spend one visual slot on detail independent of recent motion.

    Contrast is measured from pixels only. Adaptation to recent inspection
    prevents one busy location monopolizing the field. Neither the observer
    nor this transform assigns semantics or issues an effect.
    """
    if eye.canvas is None or eye.recorded:
        return None
    frame,raw = eye.canvas
    if not -2<=at/1e6-frame["when"]<90:
        return None
    image = Image.frombytes("RGB",tuple(frame["shape"]),raw)
    w,h = image.size
    if visual_state is not None:
        from .av_regions import choose
        patch = choose(image,visits,visual_state,eye.stream,at/1e6,revisit)
        if patch:
            key,crop,rect,points,score = patch
            proposal = encoding(crop,frame["uid"],key)
            proposal["area"] = dict(rect=rect,when=frame["when"],shape=[w,h],
                                    sites=points,priority=score)
            return proposal
    width,height = min(w,416),min(h,384)
    grey = image.convert("L")
    edges = ImageChops.lighter(ImageChops.difference(grey,ImageChops.offset(grey,1,0)),
                              ImageChops.difference(grey,ImageChops.offset(grey,0,1)))
    candidates = []
    for top in windows(h,height):
        for left in windows(w,width):
            box = (left,top,left+width,top+height)
            hist = edges.crop(box).histogram()
            contrast = sum(count*math.log1p(i) for i,count in enumerate(hist) if i)
            if not contrast:
                continue
            key = "detail/"+"-".join(map(str,(w,h,left,top,width,height)))
            seen = sum(1/(1+i*.08) for i,k in enumerate(reversed(visits)) if k==key)
            salience = math.log1p(contrast)/(1+seen)
            if visual_state and visual_state.source==eye.stream:
                salience *= visual_state.priority((left,top,width,height),at/1e6)
            candidates.append((salience,box,key))
    if not candidates:
        return None
    _,box,key = max(candidates)
    cut = encoding(image.crop(box),frame["uid"],key)
    cut["area"] = dict(rect=[box[0],box[1],width,height],when=frame["when"],shape=[w,h])
    return cut


def panorama(eye):
    if eye.canvas is None:
        return None
    frame,raw = eye.canvas
    shape = frame["shape"]
    image = Image.frombytes("RGB",tuple(shape),raw)
    layer = getattr(eye,"layer",None)
    point = None
    if layer:
        image,point = av_pointer_view.compose(image,layer,shape,frame["when"],[0,0,*shape])
    view = encoding(image,frame["uid"],"panorama")
    if point:
        view["cursor_layer"] = point
    view["context"] = dict(shape=shape,when=frame["when"],rect=[0,0,*shape])
    return view


def requested(db,row,image,uid):
    presented,point = av_pointer_view.receipt(db,row,image)
    view = encoding(presented,uid,"requested-view")
    view["box"] = row["result"].get("box")
    detail = None
    if point:
        view["cursor_layer"] = point
        info = row["result"]
        area = av_pointer_view.vicinity(presented,info,point["point"])
        if area:
            cut,rect = area
            detail = encoding(cut,uid,"hotspot/"+"-".join(map(str,rect)))
            detail["cursor_layer"] = point
            detail["context"] = dict(rect=rect,when=info["observed"],shape=info["shape"])
    return view,detail


def detail_frame(log,c):
    if not c.get("focus"):
        return None
    p = c["focus"][-1]
    crop = sensory.resolve(log,p)
    raw = temporal_detail.focus(crop,sensory.locate(log,p["uid"])["shape"])
    image = Image.frombytes("RGB",tuple(p["rect"][2:]),raw)
    detail = encoding(image,"situation:"+c["uid"],p["track"])
    detail.update(point=p)
    return detail


def field(log,eye,cues=()):
    c = eye.last_condition
    if not c or log.session.last is None or not c["snapshot"].get("uid"):
        return []
    uid = c["uid"]
    field = log.session.last.detach().cpu().contiguous().numpy().tobytes()
    if sha256(field).hexdigest()!=log.read(uid)["screen"]:
        raise ValueError("unbound panoramic frame")
    frames = [encoding(Image.frombytes("RGB",(160,100),field),uid,"overview")]
    for context in (*cues,c):
        view = detail_frame(log,context)
        if view and not any(f["view"]==view["view"] and f["key"]==view["key"] for f in frames):
            frames.append(view)
        if len(frames)>=3:
            break
    return frames


def code(log,ref):
    row = log.read(ref)
    if row["kind"]=="reduced":
        return dict(desc=row["desc"],projection=PIXELS)
    binary = materialize(log.db,row["code"])
    worker.decode_state(row["desc"],binary)
    return dict(desc=row["desc"],value=worker.b64(binary))


def compare(log,left,right):
    """Compare two aligned neural token grids, without asserting semantic identity."""
    import torch
    if any(log.read(k)["kind"]=="reduced" for k in (left,right)):
        return None
    def vector(ref):
        r = log.read(ref)
        return worker.decode_state(r["desc"],materialize(log.db,r["code"]))
    a,b = vector(left),vector(right)
    if a.grid!=b.grid or a.revision!=b.revision or a.code.shape!=b.code.shape:
        return None
    sim = torch.nn.functional.cosine_similarity(a.code.float(),b.code.float(),dim=1)
    return dict(平均余弦相似度=round(float(sim.mean()),5),最低相似度=round(float(sim.min()),5),
                对齐图块=sim.numel(),相同视觉编码=a.seal==b.seal,范围="外观相似度，未判定语义")


def bind_pixels(log,source):
    """Commit precisely what a remote projector will see, before generation.

    The remote projector owns the actual numerical imprint. This is a
    reproducible input, never a substitute for a stored local token grid.
    """
    w,h = source["shape"]
    raw = worker.un64(source["rgb"])
    if (not 0<w*h<=200000 or len(raw)!=3*w*h
            or sha256(raw).hexdigest()!=source["view"]):
        raise ValueError("unbound projection input")
    link = attachment(log.db,raw)
    desc = dict(key=source["key"],source=source["source"],revision=log.semantic,shape=[w,h])
    uid = "reduced:"+digest([desc,link])
    body = dict(kind="reduced",view=link,desc=desc,source=source["source"])
    log.record(uid,PIXELS,body,[body["source"]],exhibit=dict(bytes=len(raw)))
    return uid


def verify_pixels(db,node,record):
    desc = record["desc"]
    link = record["view"]
    w,h = desc["shape"]
    if (record["kind"]!="reduced" or record["source"]!=desc["source"] or
            node!="reduced:"+digest([desc,link]) or not 0<w*h<=200000
            or len(materialize(db,link))!=3*w*h):
        raise ValueError("invalid accelerated image reference")


def remember(log,value,source):
    binary = worker.un64(value["value"])
    desc = value["desc"]
    m = worker.decode_state(desc,binary)
    if (m.source,m.key,m.revision)!=(source["source"],source["key"],log.semantic):
        raise ValueError("wrong visual provenance")
    uid = "imprint:"+digest([m.source,m.key,source["view"],source["shape"]])
    body = dict(kind="impression",view=source["view"],desc=desc,code=attachment(log.db,binary),
                point=source.get("point"),source=m.source,raster=source["shape"])
    log.record(uid,VERSION,body,[m.source],exhibit=dict(write=m.seal,bytes=desc["bytes"]))
    return uid
