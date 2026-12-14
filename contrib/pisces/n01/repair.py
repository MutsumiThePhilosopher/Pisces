"""A small outcome memory for one optional follow-up after a failed action.

There are no error-to-action rules. Only a signature available before
the follow-up, the action index, and a verified outcome are retained.
The observer deliberately keeps all alternatives out of training when
it first encounters a new item.
"""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    ticket: int
    signal: tuple
    action: int
    success: bool


class Attempts:
    def __init__(self, count=2):
        if type(count) is not int or count < 2:
            raise ValueError("alternatives required")
        self.count = count
        self.votes = Counter()
        self.live = None
        self.n = 0

    def request(self, signal):
        """Predict before learning. Use the first action in a cold tie."""
        if self.live is not None:
            raise ValueError("unresolved attempt")
        if not isinstance(signal,tuple) or any(type(x) is not str or not x for x in signal):
            raise ValueError("a tuple of visible signals is required")
        tokens = frozenset(signal)
        if not tokens:
            tokens = frozenset([None])
        scores = []
        for action in range(self.count):
            pos = sum(self.votes[tag,action,True] for tag in tokens)
            neg = sum(self.votes[tag,action,False] for tag in tokens)
            scores.append((1.+pos)/(2.+pos+neg))
        chosen = max(range(self.count),key=scores.__getitem__)
        self.live = (tokens,chosen)
        return self.n,chosen,tuple(scores)

    def observe(self, result):
        """Reject unrequested and duplicated feedback, including stale attempts."""
        if self.live is None or not isinstance(result,Outcome) or type(result.success) is not bool:
            raise ValueError("unpaired feedback")
        tags = frozenset(result.signal) or frozenset([None])
        key = (tags,result.action)
        if (key!=self.live or type(result.action) is not int or
                type(result.ticket) is not int or result.ticket!=self.n):
            raise ValueError("unpaired feedback")
        for token in tags:
            self.votes[token,result.action,result.success] += 1
        self.n += 1
        self.live = None
