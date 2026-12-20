"""Project a committed synthetic election to native input IDs at compile time."""
import json

from shadow import encode, fingerprint, project


class CompilerBindings:
    """Synthetic only. Capture the election once; verify sources on every read."""

    def __init__(self, journal, election, sources):
        if journal._domain != "synthetic":
            raise ValueError("expected synthetic journal")
        decision = encode(election.decision)
        if fingerprint([election.generation, election.producer_versions,
                        json.loads(decision)]) != election.digest:
            raise ValueError("election digest does not match the selection")
        self._decision = decision
        self._sources = dict(sources)
        self._journal = journal

    def __call__(self, invocation):
        from native_sources import snapshot
        fixed = self._sources
        current = snapshot(self._journal, [item.input_id for item in fixed.values()])
        eligible = {}
        for root, source in current.items():
            if fixed.get(root) != source:
                continue
            row = self._journal.get("inbox", source.input_id, required=True)
            if invocation.thread in row.data["observation"]["threads"]:
                eligible[root] = source
        selected = project(json.loads(self._decision), ("synthetic",),
                           {root: source.revision for root, source in eligible.items()})
        return tuple(
            tuple(eligible[root].input_id for root, _ in row["roots"])
            for row in selected
        )
