"""Foveation proposals from measured contrast and empty space.

No OCR, application names, stored coordinates or accessibility information.
A point is a visible high-contrast part of a region, never a button label or
evidence of its behavior. The actor can ignore it and address any pixel.
"""
import numpy as np
from PIL import Image,ImageChops


def gradient(image):
    # Also retain chromatic edges at approximately the same luminance.
    out = None
    for layer in image.convert("RGB").split():
        d = ImageChops.lighter(ImageChops.difference(layer,ImageChops.offset(layer,1,0)),
                              ImageChops.difference(layer,ImageChops.offset(layer,0,1)))
        out = d if out is None else ImageChops.lighter(out,d)
    a = np.array(out)
    a[0] = a[:,0] = 0
    return a


def components(edges,side=6):
    """Group occupied cells; large connected regions still get tile coverage."""
    h,w = edges.shape
    blocks = np.pad(edges,((0,(-h)%side),(0,(-w)%side)))
    mass = (blocks.reshape(blocks.shape[0]//side,side,-1,side)>28).sum((1,3))
    points = set(zip(*np.nonzero(mass>=2)))
    while points:
        y,x = points.pop()
        low,high,left,right = y,y,x,x
        q = [(y,x)]
        while q:
            v,u = q.pop()
            for i in (-1,0,1):
                for j in (-1,0,1):
                    p = v+i,u+j
                    if p not in points:
                        continue
                    points.remove(p)
                    q.append(p)
                    low,high = min(low,p[0]),max(high,p[0])
                    left,right = min(left,p[1]),max(right,p[1])
        l,t,r,b = map(int,(left*side,low*side,min(w,(right+1)*side),min(h,(high+1)*side)))
        ys,xs = np.nonzero(edges[t:b,l:r]>28)
        if len(xs)>=10 and r-l>=6 and b-t>=6:
            yield (l+int(xs.min()),t+int(ys.min()),l+int(xs.max())+1,t+int(ys.max())+1,len(xs))


def merge(items,vertical):
    """Group adjacent parts at reading scale, including separated fragments."""
    axis = int(vertical)
    frozen = []
    for cur in sorted(items,key=lambda p:(p[axis],p[1-axis],p)):
        l,t,r,b,size,*rest = cur
        parts = rest[0] if rest else [cur]
        best = None
        for i,other in enumerate(frozen):
            x,y,u,v,n,first = other
            gap = t-v if vertical else l-u
            a0,a1,b0,b1 = (l,r,x,u) if vertical else (t,b,y,v)
            common = min(a1,b1)-max(a0,b0)
            aligned = common/max(1,min(a1-a0,b1-b0))
            if aligned<.45 or gap>(46 if vertical else 13) or gap<(-5 if vertical else -3):
                continue
            if vertical and abs(a0+a1-b0-b1)>max(24,.66*max(a1-a0,b1-b0)):
                continue
            if max(u,r)-min(x,l)>320 or max(b,v)-min(t,y)>132:
                continue
            score = gap+abs(a0+a1-b0-b1)*.16
            if best is None or score<best[0]:
                best = score,i
        if best is not None:
            x,y,u,v,n,first = frozen.pop(best[1])
            frozen.append((min(l,x),min(t,y),max(r,u),max(v,b),size+n,first+parts))
        else:
            frozen.append((l,t,r,b,size,parts))
    return frozen


def candidates(image):
    edges = gradient(image)
    w,h = image.size
    groups = [p for p in components(edges) if p[2]-p[0]<=360 and p[3]-p[1]<=170]
    # Very textured content is handled at larger scale by the fallback.
    if not groups or len(groups)>512:
        return []
    regions = []
    for l,t,r,b,count,parts in merge(merge(groups,False),True):
        dx,dy = r-l,b-t
        if count<44 or min(dx,dy)<7:
            continue
        cx,cy = (r+l)//2,(b+t)//2
        width,height = min(w,max(112,dx+40)),min(h,max(84,dy+36))
        x,y = min(w-width,max(0,cx-width//2)),min(h-height,max(0,cy-height//2))
        extra = int(np.count_nonzero(edges[y:y+height,x:x+width]>28))-count
        distinct = count/(count+max(0,extra))
        # No reference to the origin or absolute screen position in the score.
        benefit = .49+.58*distinct+.13*min(len(parts)-1,2)+.18*min(count,800)/800.
        points = [((i+k-1)//2,(j+v-1)//2) for i,j,k,v,n in
                  sorted(parts,key=lambda p:-p[4])[:4]]
        regions.append((benefit,(x,y,width,height),points))
    return sorted(regions,reverse=True)[:72]


def choose(image,visits,visual_state,stream,when,revisit=None):
    best = None
    recent = list(reversed(visits))
    for value,rect,points in candidates(image):
        key = "region/"+"-".join(map(str,(*image.size,*rect)))
        if visual_state is not None and visual_state.source==stream:
            value *= visual_state.priority(rect,when)
        # A candidate sharing context with several other images is not
        # equivalent to an inspection of that region on its own.
        fatigue = sum(1./(1+i*.045) for i,k in enumerate(recent)
                      if k=="examined/"+key)
        # A recent peripheral glance costs a little, a directed inspection
        # costs much more. Neither can reserve a view indefinitely.
        fatigue += sum(.09/(1+i*.35) for i,k in enumerate(recent) if k==key)
        value /= 1+fatigue*2.5
        if revisit and tuple(revisit["rect"])==rect:
            value += 3.
        if best is None or value>best[0]:
            best = value,rect,key,points
    if best is None or best[0]<.86:
        return None
    value,(x,y,w,h),key,points = best
    crop = magnify(image.crop((x,y,x+w,y+h)))
    return key,crop,[x,y,w,h],points,round(value,5)


def magnify(crop):
    w,h = crop.size
    zoom = min(3.,464/w,316/h)
    if zoom>1.:
        crop = crop.resize((round(w*zoom),round(h*zoom)),Image.Resampling.LANCZOS)
    return crop
