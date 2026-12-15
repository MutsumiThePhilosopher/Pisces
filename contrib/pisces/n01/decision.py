"""Query-conditioned inspection over one fixed batch of forecasts."""
import math


def inspect(ticket,rows,weights,cost,coverage,source,prior):
    """Expected improvement if an observation reveals which utility row applies.

    The utility is one for selecting a conditionally preferred action, sharing
    exact ties. It is not a calibrated probability of physical success.
    """
    if (not rows or not rows[0] or len(rows)!=len(weights)
            or any(len(row)!=len(rows[0]) for row in rows)
            or type(cost) not in (int,float) or not math.isfinite(cost) or cost<0
            or type(coverage) not in (int,float) or not 0<=coverage<=1
            or any(not math.isfinite(p) or not 0<=p<=1 for p in weights)
            or not math.isclose(math.fsum(weights),1.,abs_tol=1.e-6)
            or any(not math.isfinite(s) for row in rows for s in row)):
        raise ValueError("finite comparable conditional scores, weights and cost required")
    law = []
    for row in rows:
        peak = max(row)
        winners = [abs(peak-s)<=1.e-7 for s in row]
        law.append([float(win)/sum(winners) for win in winners])
    expected = [math.fsum(p*x for p,x in zip(weights,column)) for column in zip(*law)]
    best = max(range(len(expected)),key=expected.__getitem__)
    informed = math.fsum(p*max(r) for p,r in zip(weights,law))
    gain = max(0.,informed-expected[best])*coverage
    return dict(ticket=ticket,inspect=gain>cost+1.e-8,gain=gain,net=gain-cost,cost=cost,
                coverage=coverage,selected=best,utility=expected,conditional=rows,
                weights=weights,prior=prior,source=source)
