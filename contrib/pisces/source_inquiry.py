"""Local source hypotheses from revisable, permissioned examples."""
from collections import Counter
from math import isfinite, log2


def entropy(values):
    counts = Counter(values)
    return sum(n/len(values)*log2(len(values)/n) for n in counts.values())


class Examples:
    """Only an independent trusted fixture may supply verified labels."""
    def __init__(self, source_count):
        if type(source_count) is not int or source_count < 2:
            raise ValueError("expected the independent cohort size")
        self.source_count = source_count
        self.rows = {}

    def revise(self, event, revision, source, readings, *, verified):
        if verified is not True or type(revision) is not int or revision < 1:
            return
        previous = self.rows.get(event)
        if previous and previous[0] > revision:
            return
        new = (revision, source, dict(readings) if source is not None else {})
        if previous and previous[0] == revision and previous != new:
            new = (revision, None, {})
        self.rows[event] = new
        # The known population can grow. Forgetting a trace cannot shrink it.
        self.source_count = max(self.source_count, len({label for _, label, _ in self.rows.values()
                                                        if label is not None}))

    def confirmed_source(self, event):
        """Only a current verified record can supply a source, never a hypothesis."""
        return self.rows[event][1] if event in self.rows else None

    def investigate(self, event, proposal, outcome, permits, read, budget):
        """Ask only after observing an unexpected change during a deliberate wait.

        permits() returns the currently authorized probes and their costs.
        read() is a bounded local fixture callback. Never infer a verified
        label from a match against the archive.
        """
        if not isfinite(budget) or budget < 0:
            raise ValueError("invalid budget")
        result = dict(state="unknown", hypothesis=None, probes=[], remaining=budget)
        if outcome != "prediction_failed" or proposal["act"] or proposal["predicted"] is None:
            return result
        evidence = {}
        while True:
            grants = permits()
            if not evidence.keys() <= grants.keys():
                return result
            archive = [(label, row) for key, (_, label, row) in self.rows.items()
                       if key != event and label is not None]
            # A disappearing source is a gap, not evidence against that source.
            support = Counter(label for label, _ in archive)
            if len(support) < self.source_count or min(support.values()) < 3:
                return result
            matches = [(label, row) for label, row in archive
                       if all(row.get(k) == v for k, v in evidence.items())]
            counts = Counter(label for label, _ in matches)
            if len(counts) == 1 and evidence and len(matches) >= 3:
                # Never take a single noisy conjunction as a stable signature.
                if len(matches) != support[next(iter(counts))]:
                    return result
                result.update(state="hypothesis", hypothesis=next(iter(counts)))
                return result
            if len(counts) < 2:
                return result
            before = entropy([label for label, _ in matches])
            options = []
            for probe, cost in grants.items():
                if (probe in evidence or not isfinite(cost) or cost <= 0 or cost > result["remaining"]
                        or any(row.get(probe) is None for _, row in matches)):
                    continue
                groups = {}
                for label, row in matches:
                    groups.setdefault(row[probe], []).append(label)
                # Avoid high-cardinality probes that merely memorize individual events.
                if min(map(len, groups.values())) < 3:
                    continue
                residual = sum(len(group)/len(matches)*entropy(group) for group in groups.values())
                gain = before - residual
                if gain > 1e-9:
                    options.append((gain/cost, gain, probe))
            if not options:
                return result
            _, gain, probe = max(options)
            result["remaining"] -= grants[probe]
            result["probes"].append(dict(key=probe, bits=round(gain, 5)))
            response = read(event, probe)
            if (not isinstance(response, dict) or response.get("event") != event
                    or response.get("probe") != probe or response.get("verified") is not True
                    or type(response.get("value")) is not str):
                return result
            evidence[probe] = response["value"]
