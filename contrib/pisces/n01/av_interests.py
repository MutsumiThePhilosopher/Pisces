"""Unfinished perceptual encounters in the existing workspace.

The first report about a detail can generate a question *later*. Compete on
novelty, overlap with current responsibilities, and an observed absence of
investigation. A report never becomes an obligation, a tool call or proof.
"""
from collections import OrderedDict,deque
import math
import re


def terms(text):
    # Character trigrams cover scripts without word dividers. Disregard
    # shifting numbers on timers. Use the same basis for every text source.
    parts = re.findall(r"[^\W\d_]+",text.casefold())
    return {s[i:i+3] for s in parts for i in range(len(s)-2)}


def concern(data):
    activity = (data.get("当前活动_你先前的打算") or {}).get("当前") or {}
    goals = [activity.get(k,"") for k in ("原目标","自己留下的承诺","未决")]
    return terms(" ".join([data.get("身份",""),*goals]))


class Opportunities:
    def __init__(self):
        self.open = OrderedDict()
        self.spent = deque(maxlen=128)
        self.earlier = deque(maxlen=48)
        self.reference = set()
        self.selected = None
        self.history = None
        self.compared = None
        self.sights = OrderedDict()
        self.goals = OrderedDict()
        self.pursuits = deque(maxlen=32)
        self.progress = {}
        self.observation = None
        self.offered = None

    def enter(self,snapshot):
        self.reference = concern(snapshot.get("data",{}))
        frame = snapshot.get("focus") or {}
        self.observation = snapshot.get("investigating")
        # A prepared input might be superseded or interrupted by a lease
        # change. Only a model-authored outcome spends the opportunity.
        self.offered = frame.get("goal_ref")
        addressed = frame.get("follows")
        self.compared = addressed
        if addressed and frame.get("decision"):
            self.open.pop(addressed,None)
            self.spent.append(addressed)
        # A change of circumstances does not make an unobserved outcome true.
        self.selected = None

    def record(self,fixation,row,uid):
        request = row["request"]
        if self.offered and self.offered not in self.pursuits:
            self.pursuits.append(self.offered)
        self.offered = None
        if uid and request.get("goal") and not request.get("done"):
            for key in list(self.goals):
                prior = self.goals[key]
                if prior["activity"]!=row.get("activity"):
                    continue
                if prior["goal"]==request["goal"][:240] or key not in self.progress:
                    self.goals.pop(key)
                    self.progress.pop(key,None)
                else:
                    # Shifting tasks after an incomplete investigation is
                    # not a completion. Preserve only evidence-backed threads.
                    prior["interrupted"] = True
            self.goals[uid] = dict(goal=request["goal"][:240],when=row.get("produced",0),
                              activity=row.get("activity"),refs=tuple(row.get("refs",())))
            if len(self.goals)>12:
                removed,_ = self.goals.popitem(last=False)
                self.progress.pop(removed,None)
        if request.get("done"):
            for key in list(self.goals):
                if self.goals[key]["activity"]==row.get("activity"):
                    del self.goals[key]
                    self.progress.pop(key,None)
        elif self.observation and uid and not request.get("tool"):
            self.reconsider(request,row,uid)
        if self.compared and (request.get("tool") or request.get("done")
                              or not request.get("finding")):
            self.open.pop(self.compared,None)
            self.spent.append(self.compared)
        text = request.get("finding","")
        words = terms(text)
        redundancy = max((len(words&s)/max(1,len(words|s)) for s in self.earlier),default=0.)
        if words:
            self.earlier.append(words)
        if not fixation or request.get("done"):
            return
        key = fixation["key"]
        if words and uid and fixation["source"] in row.get("refs",()):
            self.sights[uid] = dict(fixation,uid=uid,finding=text[:160],
                                    terms=words,reasons=tuple(row["refs"]))
            self.sights.move_to_end(uid)
            if len(self.sights)>256:
                self.sights.popitem(last=False)
        if request.get("tool"):
            self.open.pop(key,None)
            self.spent.append(key)
            return
        if (not words or not uid or key in self.spent or key in self.open
                or fixation["source"] not in row.get("refs",()) or redundancy>.82):
            return
        self.open[key] = dict(fixation,uid=uid,finding=text[:160],novelty=1.-redundancy,
                              terms=words,reasons=tuple(row["refs"]))
        if len(self.open)>48:
            self.open.popitem(last=False)

    def reconsider(self,request,row,uid):
        """A single self-report is not proof that the effort has finished.

        Renew an actual goal only following a new, relevant response to
        evidence. Repetitions of the same thought buy no more attention.
        """
        thought = (request.get("question") or request.get("next") or request.get("finding") or "")[:220]
        earlier = self.observation
        words = terms(thought)
        if not words:
            return
        for key,g in self.goals.items():
            if (key not in self.pursuits or g["activity"]!=row.get("activity")
                    or g["goal"]!=earlier.get("自己提出的目标")):
                continue
            common = terms(g["goal"])&words
            if len(common)<2 and not (request.get("question") or request.get("next")):
                continue
            old = self.progress.get(key,{})
            seen = old.get("seen",[])
            if len(seen)>=3 or any(len(s&words)/len(s|words)>.72 for s in seen):
                continue
            self.progress[key] = dict(note=thought,source=uid,refs=tuple(row.get("refs",())),
                                      seen=[*seen,words],when=row["produced"])
            self.pursuits.remove(key)

    def bid(self,now):
        if self.selected:
            return self.selected
        if self.history is None:
            return None
        directed = self.locate(now)
        if directed:
            self.selected = directed
            return directed
        choices = []
        for key,item in list(self.open.items()):
            age = (now-item["when"])/1.e6
            if age<0 or age>1800 or not all(self.history(r,now) for r in (*item["reasons"],item["uid"])):
                del self.open[key]
                continue
            overlap = len(item["terms"]&self.reference)
            value = (.55*item["novelty"]+math.log1p(overlap)*.65)/(1.+age/600.)
            choices.append((value,item["when"],key,overlap))
        if not choices:
            return None
        score,_,key,count = max(choices)
        item = self.open[key]
        # Renew once, as evidence for an open question. No particular
        # operation (or any operation) is required.
        self.selected = dict(rect=item["rect"],key=key,when=item["when"],uid=item["uid"],
                    pending=item["finding"],relevance=round(score,5),overlap=count)
        return self.selected

    def locate(self,now):
        """A self-authored goal can recall an earlier, grounded reading.

        Rank lexical overlap with the goal, discounting terms common across
        observed regions. This is a cue for a comparison of current pixels.
        It cannot authorize a click or assert that anything is still there.
        """
        from collections import Counter
        freq = Counter(t for v in self.sights.values() for t in v["terms"])
        def weight(term):
            return math.log1p((1+len(self.sights))/(1+freq[term]))
        choices = []
        for uid,goal in reversed(self.goals.items()):
            trail = self.progress.get(uid)
            age = (now-(trail or goal)["when"])/1.e6
            if trail and not all(self.history(k,now) for k in (*trail["refs"],trail["source"])):
                continue
            if (not 0<=age<=1800 or uid in self.pursuits or uid==self.offered
                    or not all(self.history(k,now) for k in (uid,*goal["refs"]))):
                continue
            text = terms(goal["goal"])
            total = sum(weight(t) for t in sorted(text))
            for k,past in self.sights.items():
                if not past["when"]<goal["when"] or now-past["when"]>3600_000_000:
                    continue
                shared = text&past["terms"]
                if len(shared)<2:
                    continue
                match = sum(weight(t) for t in sorted(shared))/total
                if match<.33 or not all(self.history(r,now) for r in (past["uid"],*past["reasons"])):
                    continue
                credit = .68 if goal.get("interrupted") else 1.
                choices.append((credit*match/(1+age/1200),past["when"],uid,k,len(shared)))
        if not choices:
            return None
        score,_,uid,k,count = max(choices)
        item = self.sights[k]
        trail = self.progress.get(uid,{})
        return dict(rect=item["rect"],key=item["key"],when=item["when"],uid=item["uid"],
                    pending=item["finding"],relevance=round(score,5),overlap=count,
                    progress=trail.get("note"),progress_ref=trail.get("source"),
                    interrupted=self.goals[uid].get("interrupted",False),
                    goal=self.goals[uid]["goal"],goal_ref=uid)

    def miss(self):
        if self.selected:
            if self.selected.get("goal_ref"):
                self.pursuits.append(self.selected["goal_ref"])
            self.open.pop(self.selected["key"],None)
            self.selected = None
