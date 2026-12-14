"""Offline idle rounds with a strictly delayed utility teacher."""
from collections import Counter
from dataclasses import dataclass

import torch

from .encounters import ACTIONS
from .event_fit import projected
from .initiative import Signals,encode


@dataclass
class Effect:
    page_success: torch.Tensor
    language: torch.Tensor
    forecast: torch.Tensor
    action: torch.Tensor

    def utility(self):
        # Two requests may eventually arrive, one for each formal view.
        return self.page_success[:,1::3].sum(1)

    def all_right(self):
        return self.page_success&self.language&self.forecast


class World:
    def __init__(self,resolver,features):
        self.resolver = resolver
        self.memory = resolver.memory
        self.index = features.index
        self.obs,self.queries = projected(resolver,features)

    def perceive(self,observations,authority):
        """Ingest only the received portion of the timeline and available actions."""
        s = self.memory.c.slots
        tokens = []
        timing = []
        rights = []
        for rows,allowed in zip(observations,authority,strict=True):
            pad = s-len(rows)
            if not 1<=pad<s or len(allowed)!=len(rows):
                raise ValueError("need one free slot for a potential real update")
            tokens.append([-1]*pad+[self.index[x] for x,_ in rows])
            timing.append([0]*pad+[t for _,t in rows])
            rights.append([False]*pad+list(allowed))
        tokens = torch.tensor(tokens)
        state = self.memory.packed(self.obs[tokens.clamp_min(0)],torch.tensor(timing),tokens>=0)
        return state,encode(self.resolver,state,torch.tensor(rights))

    def arrive(self,cases,chunk=128):
        states,features = [],[]
        for j in range(0,len(cases),chunk):
            part = cases[j:j+chunk]
            state,visible = self.perceive([c.shown() for c in part],[c.allowed for c in part])
            states.append(state)
            features.append(visible)
        return torch.cat(states),Signals(*(torch.cat(piece) for piece in zip(*features)))

    def release(self,cases,state,choices):
        """Only a selected entry can supply a new observation. No expiry for repeats."""
        if choices.shape!=(len(cases),) or choices.dtype!=torch.long or (choices< -1).any():
            raise ValueError("invalid exposure list")
        touched = []
        notices = []
        for i,(case,slot) in enumerate(zip(cases,choices.tolist(),strict=True)):
            row = case.detail(None if slot==-1 else slot)
            if row is not None:
                touched.append(i)
                notices.append(self.index[row])
        changed = torch.zeros(len(cases),dtype=torch.bool)
        if not touched:
            return state,changed
        changed[touched] = True
        # All conditions receive the same idle interval. To isolate information,
        # releases occur at the evaluation instant, not after added clock ticks.
        candidate = state.clone()
        projected = self.obs[notices]
        last = torch.cat((projected,torch.zeros_like(projected[:,:1]),torch.ones_like(projected[:,:1])),1)
        candidate[touched] = torch.cat((state[touched,1:],last[:,None]),1)
        return candidate,changed

    def test(self,cases,state,chunk=128):
        """Only the experimenter asks future questions and simulates their actions."""
        queries = torch.tensor([[self.index[q.text] for q in c.future] for c in cases])
        results = []
        for selected in torch.arange(len(cases)).split(chunk):
            head = self.resolver(state[selected],self.queries[queries[selected]])
            results.append((head.word.argmax(-1),head.forecast>0,head.policy.argmax(-1)))
        word,pages,action = [torch.cat(group) for group in zip(*results)]
        success,target = [],[]
        for i,case in enumerate(cases):
            visits = []
            answers = []
            for q,a in zip(case.future,action[i].tolist(),strict=True):
                receipt = case.scene.execute(q,ACTIONS[a])
                visits.append(case.scene.score(q,receipt))
                answers.append(case.scene.evidence(q)[1].day)
            success.append(visits)
            target.append(answers)
        truth = torch.tensor(target)
        expected = torch.nn.functional.one_hot(truth,8)[:,:,:7].bool()
        return Effect(torch.tensor(success,dtype=torch.bool),word==truth,(pages==expected).all(-1),action)

    @torch.no_grad()
    def collect(self,cases,seed):
        state,visible = self.arrive(cases)
        allowed = visible.permitted
        if not allowed.any(1).all():
            raise ValueError("no exploration option")
        # Randomized training exposures. The network never receives the
        # chosen slot as an input; loss is evaluated on its output row only.
        draw = torch.Generator().manual_seed(seed)
        selected = torch.multinomial(allowed.float(),1,generator=draw)[:,0]
        changed,novel = self.release(cases,state,selected)
        before = self.test(cases,state)
        after = self.test(cases,changed)
        gain = after.utility()-before.utility()
        return visible,selected,gain,novel


def names(cases,selected):
    return Counter(case.audit(None if j<0 else j) for case,j in zip(cases,selected.tolist(),strict=True))
