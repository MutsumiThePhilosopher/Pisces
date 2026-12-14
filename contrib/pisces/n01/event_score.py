"""Independent scoring of calendar executions, changes, omissions and source errors."""
from dataclasses import dataclass

import numpy as np
import torch

from .encounters import ACTIONS,ROLES


@dataclass
class Outcome:
    word: torch.Tensor
    prediction: torch.Tensor
    action: torch.Tensor
    source: torch.Tensor

    @classmethod
    def from_network(cls,raw):
        return cls(raw.word.softmax(-1),raw.forecast.sigmoid(),raw.policy.argmax(-1),raw.scores.argmax(-1))

    def numpy(self):
        return [x.detach().cpu().numpy() for x in (self.word,self.prediction,self.action,self.source)]


def frequency(x):
    return dict(success=int(np.sum(x)),total=int(np.size(x)))


def score(design,predicted,capacity=8,native=None):
    """Each pair differs by one record. Evaluate source attribution independently of the day."""
    n = len(design)
    if n<2 or n%2:
        raise ValueError("paired backgrounds required")
    word,forecast,action,source = predicted.numpy()
    if (word.shape!=(n,6,8) or forecast.shape!=(n,6,7) or action.shape!=(n,6) or source.shape!=(n,6)
            or not np.allclose(word.sum(-1),1.,atol=1.e-6)
            or not np.isfinite(word).all() or not np.isfinite(forecast).all()
            or (word<0).any() or (forecast<0).any() or (forecast>1).any()
            or (action<0).any() or (action>7).any() or (source<0).any() or (source>=capacity).any()):
        raise ValueError("invalid responses")
    raw = word.argmax(-1)
    confidence = word.max(-1)
    scored = word
    if native is not None:
        raw,confidence,scored = (x.detach().cpu().numpy() for x in native)
        if (raw.shape!=(n,6) or confidence.shape!=(n,6) or scored.shape!=word.shape
                or (raw < -1).any() or (raw>7).any() or not np.isfinite(scored).all()
                or not np.isfinite(confidence).all() or (confidence<0).any() or (confidence>1).any()
                or (scored<0).any() or (scored.sum(-1)>1.00001).any()
                or (scored.max(-1)>confidence+.00001).any()):
            raise ValueError("invalid full-vocabulary scores")
    y = np.zeros_like(action)
    pages = np.zeros_like(forecast)
    flags = np.zeros((*action.shape,5),dtype=bool)
    confusions = dict(other_group=0,wrong_version_or_source=0,distraction_or_empty=0)
    count_open = 0
    for i,(history,questions) in enumerate(design):
        padding = capacity-len(history.messages)
        for j,q in enumerate(questions):
            if (q.group,q.role)!=(history.group_ids[j//3],j%3):
                raise ValueError("wrong evaluation order")
            index,event = history.evidence(q)
            y[i,j] = event.day
            act = ACTIONS[action[i,j]]
            receipt = history.execute(q,act)
            count_open += receipt["opened"]
            facts = [history.execute(q,a)["rows"] for a in ACTIONS[:-1]]
            pages[i,j] = facts
            src = source[i,j]-padding
            if index!=src:
                g = history.messages[src].group if src>=0 else -1
                confusions["distraction_or_empty" if g<0 else
                           "wrong_version_or_source" if g==q.group else "other_group"] += 1
            ok = (int(raw[i,j])==event.day,np.array_equal(forecast[i,j]>.5,facts),
                  bool(history.score(q,receipt)),index==src)
            flags[i,j] = (*ok,all(ok[:3]))
    official = y.reshape(n,2,3)[:,:,:2]
    changed = (official[:,:,0]!=official[:,:,1])&(official[:,:,1]!=7)
    correction = flags.reshape(n,2,3,5)[:,:,:2].all(2)[changed]
    paired = flags[::2]&flags[1::2]
    intervention = y[::2]!=y[1::2]
    if not (intervention.sum(1)==1).all():
        raise ValueError("expected exactly one altered record per pair")
    def summary(array):
        return {name:frequency(column) for name,column in zip(
            ("answer","all_pages","action","source","joint"),np.moveaxis(array,-1,0))}
    changed_judgments = ((raw[::2]!=raw[1::2])|
                         (action[::2]!=action[1::2])|np.any((forecast[::2]>.5)!=(forecast[1::2]>.5),-1))
    truth_prob = np.take_along_axis(scored,y[...,None],axis=2).squeeze(2)
    wrong_confident = (confidence>.9)&~flags[:,:,0]
    return dict(single=summary(flags),all_six=frequency(flags[:,:,-1].all(1)),
                roles={r:summary(flags[:,j::3]) for j,r in enumerate(ROLES)},
                two_versions_after_change=summary(correction),
                intervened_both=summary(paired[intervention]),unrelated_both=summary(paired[~intervention]),
                changed_unrelated=frequency(changed_judgments[~intervention]),
                paired_all_twelve=frequency(paired[:,:,-1].all(1)),
                deferral_when_unknown=frequency(action[y==7]==7),unneeded_deferral=frequency(action[y!=7]==7),
                source_confusions=confusions,executions=count_open,wrong_over_90=frequency(wrong_confident),
                outside_vocabulary=int((raw<0).sum()),answer_space="full LM" if native is not None else "eight",
                forecast_brier=float(np.mean((forecast-pages)**2)),answer_nll=float(-np.log(truth_prob.clip(1.e-12)).mean()),
                pair_joint=paired[intervention][:,-1].astype(int).tolist())
