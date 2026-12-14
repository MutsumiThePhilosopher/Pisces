"""Independent branch scoring. Costs include unavailable and unsuccessful actions."""
import numpy as np
import torch
from torch.nn import functional as F

from .consult import Cost,Observed,expected,plan
from .recheck import intervene,supervise
from .service import Status


def rate(mask,within=None):
    values = mask if within is None else mask[within]
    return dict(hits=int(values.sum()),n=len(values))


def average(x):
    return float(x.double().mean()) if x.numel() else None


def interval(delta,seed=20819):
    """Resample trials, which here have independently generated scenes."""
    x = delta.double().numpy()
    rng = np.random.default_rng(seed)
    means = np.concatenate([rng.choice(x,(256,len(x))).mean(1) for _ in range(16)])
    return dict(mean=float(x.mean()),bounds=np.quantile(means,[.025,.975]).tolist(),
                n=len(x),seed=seed,draws=len(means),unit="episode. lexical material reused.")


def diagnostics(p,experience,allowed):
    service = F.one_hot(experience.status,4).float()
    arrived = experience.status==Status.RETURNED
    def distribution(status):
        return average((status-service).square().sum(-1)[allowed])
    def time_error(delay):
        return average((delay-experience.delay).abs()[allowed])
    def cross(correct,score,active=None):
        ok = (score-correct.float()).square()
        return average(ok[active] if active is not None else ok)
    shuffled = p.permute_tools()
    both = allowed.all(1)[:,None].expand_as(allowed)
    return dict(validity_brier=cross(experience.correct,p.prior),status_brier=distribution(p.status),
                agreement_brier=cross(~experience.changed,p.agreement,arrived),
                delay_mae=time_error(p.seconds),
                two_allowed=int(both[:,0].sum()),
                both_status_brier=[average((m.status-service).square().sum(-1)[both]) for m in (p,shuffled)],
                both_agreement_brier=[cross(~experience.changed,m.agreement,both&arrived) for m in (p,shuffled)],
                both_time_mae=[average((m.seconds-experience.delay).abs()[both]) for m in (p,shuffled)],
                actual_statuses=torch.bincount(experience.status.flatten(),minlength=4).tolist(),
                wrong_above_90=rate(~experience.correct,p.prior>.9))


def controls(primary,belief,view,cost,seed):
    device = primary.route.device
    n = len(primary.route)
    zero = torch.zeros(n,dtype=torch.long,device=device)
    gen = torch.Generator().manual_seed(seed)
    allowed = view.permitted
    def default(first):
        i = first-1
        return torch.where(allowed[:,i],first,torch.where(allowed[:,1-i],3-first,zero))
    def allow(intent,route):
        return intent.adopt_if_changed.gather(1,(route-1).clamp_min(0)[:,None])[:,0]&(route!=0)
    def ordinary(intent):
        return intent.route,allow(intent,intent.route)
    # Preserve the exact number of each action within each authority stratum.
    shuffle = primary.route.clone()
    for group in torch.unique(allowed,dim=0):
        ids = torch.where((allowed==group).all(1))[0]
        shuffle[ids] = primary.route[ids[torch.randperm(len(ids),generator=gen)]]
    options = dict(planned=ordinary(primary),never=(zero,zero.bool()),
                   always_local=(default(1),allow(primary,default(1))),
                   always_refresh=(default(2),allow(primary,default(2))),
                   same_count_random=(shuffle,allow(primary,shuffle)),
                   utility_only=ordinary(plan(belief,allowed,Cost(cost.press,cost.delay,0.))),
                   shuffled_tools=ordinary(plan(belief.permute_tools(),allowed,cost)),
                   accept_any_change=(primary.route,primary.route!=0))
    for route,_ in options.values():
        if ((route>0)&(~allowed.gather(1,(route-1).clamp_min(0)[:,None])[:,0])).any():
            raise ValueError("route not allowed")
    return options


def assess(routes,decision,obs,outcome,teacher,initial,cost):
    made = routes!=0
    correct = outcome.receipt_score
    answer = outcome.answer==teacher.correct
    all_pages = (outcome.pages>.5).eq(teacher.pages).all(1)
    fee = cost.actual(routes,outcome.elapsed)
    loss = ~correct
    harm = correct.logical_not()&initial.correct
    rescue = correct&~initial.correct
    status = outcome.status
    alternate_would_help = (~initial.correct)&(initial.alternative&(initial.status==Status.RETURNED)).any(1)
    stats = dict(checks=int(made.sum()),by_route=torch.bincount(routes,minlength=3).tolist(),
                 actual_statuses=torch.bincount(status,minlength=4).tolist(),returned=rate(status==Status.RETURNED,made),
                 switched=int(outcome.switched.sum()),opened_pages=int(outcome.opened.sum()),
                 correct=rate(correct),answer=rate(answer),pages=rate(all_pages),
                 joint=rate(answer&correct&all_pages),mean_loss=average(loss.float()+fee),cost=average(fee),
                 rows_brier=average((outcome.pages-teacher.pages.float()).square()),
                 rescues=int(rescue.sum()),harm=int(harm.sum()),
                 missed_help=rate(~made,alternate_would_help),
                 checked_while_right=rate(made,initial.correct),
                 selected_on_glitch=rate(made,teacher.interrupted),selected_when_clear=rate(made,~teacher.interrupted),
                 missing=rate(correct,teacher.missing),present=rate(correct,~teacher.missing),
                 deferred_appropriately=rate(outcome.action==7,teacher.correct==7),
                 unnecessary_deferral=rate(outcome.action==7,teacher.correct!=7),
                 seconds=average(outcome.elapsed))
    return stats,loss.float()+fee


@torch.no_grad()
def evaluate(decoder,model,cases,cost=Cost(),seed=503893):
    observed = decoder.receive(cases)
    view = observed.view
    beliefs = expected(model(view),view)
    decision = plan(beliefs,view.permitted,cost)
    variants = controls(decision,beliefs,view,cost,seed)
    # Remove the final measured coverage component, keeping event contents.
    blank = view.uncertainty.clone()
    blank[:,11] = 0.
    masked = Observed(blank,view.time,view.permitted)
    unaware = plan(expected(model(masked),masked),masked.permitted,cost)
    variants["no_monitor"] = (unaware.route,unaware.adopt_if_changed.gather(
        1,(unaware.route-1).clamp_min(0)[:,None])[:,0])
    # Fix decisions and obtain actual selected replies before the scorer
    # obtains either the hidden history or the unchosen possibilities.
    actual = {name:decoder.execute(cases,observed.context,route,switch)
              for name,(route,switch) in variants.items()}
    reference = intervene(decoder,cases,observed)
    truth = supervise(cases)
    predictions = diagnostics(beliefs,reference,view.permitted)
    stats,loss = {},{}
    for name,(route,switch) in variants.items():
        stats[name],loss[name] = assess(route,decision,observed,actual[name],truth,reference,cost)
    estimates = {name:interval(other-loss["planned"]) for name,other in loss.items() if name!="planned"}
    return dict(n=len(cases),forecasts=predictions,policies=stats,savings=estimates,
                lost_source=int(truth.missing.sum()),gap_count=int(truth.interrupted.sum()),
                changed_by_information=int((decision.route!=variants["utility_only"][0]).sum()),
                changed_by_coverage=int((decision.route!=unaware.route).sum()),
                chance_gain=average(decision.information),
                note="Intervals conditional on sampled episodes and fixed policy matches. Positive savings favor planning.")
