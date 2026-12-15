"""A wider surround for a small fixation, acquired from the same pixels.

Find an extended surface by agreement with the prevalent local colour.
No application metadata, string matching or assumptions about the screen
origin. A surround is an optional second scale, not an object identity.
"""
import numpy as np


def extend(scores,lo,hi,limit):
    anchor = (lo+hi)//2
    mask = np.flatnonzero(scores[lo:hi]>=.4)+lo
    if len(mask)<(hi-lo)*.4:
        return None
    # Start on actual supporting pixels near the middle of the fixation.
    at = int(mask[np.argmin(np.abs(mask-anchor))])
    edges = np.flatnonzero(scores<.17)
    before = edges[edges<at]
    after = edges[edges>at]
    left = int(before[-1])+1 if len(before) else 0
    right = int(after[0]) if len(after) else len(scores)
    if min(hi,right)-max(lo,left)<(hi-lo)*.7:
        return None
    left,right = min(left,lo),max(right,hi)
    if right-left>limit:
        left = max(left,min(anchor-limit//2,right-limit))
        right = left+limit
    return left,right


def surround(image,rect):
    x,y,w,h = rect
    W,H = image.size
    if not (0<=x<x+w<=W and 0<=y<y+h<=H and w<=510 and h<=340):
        return None
    rgb = np.asarray(image)
    local = rgb[y:y+h,x:x+w].astype(np.int32)
    bins = (local[:,:,0]//16)*256+(local[:,:,1]//16)*16+local[:,:,2]//16
    votes = np.bincount(bins.ravel())
    mode = int(votes.argmax())
    if votes[mode]<w*h*.38:
        return None
    centre = np.median(local[bins==mode],axis=0).astype(np.int16)
    def coverage(data,axis):
        match = np.ones(data.shape[:2],dtype=bool)
        for k,c in enumerate(centre):
            match &= (data[:,:,k]>=int(c)-18)&(data[:,:,k]<=int(c)+18)
        return match.mean(axis=axis)
    span = extend(coverage(rgb[y:y+h],0),x,x+w,704)
    if span is None:
        return None
    left,right = span
    rows = extend(coverage(rgb[:,left:right],1),y,y+h,488)
    if rows is None:
        return None
    top,bottom = rows
    area = (right-left)*(bottom-top)
    if area<2*w*h or area>.78*W*H:
        return None
    return [left,top,right-left,bottom-top]
