"""A two-site synthetic world for observing unprompted activities."""

from collections import Counter
from dataclasses import dataclass

from .gym import Candidate, Event, REST, THINK, WAIT, View


@dataclass(frozen=True)
class ActivityEvent:
    kind: str
    target: str
    version: int


class Habitat:
    """The environment advances even when there is no policy choice."""

    def __init__(self, *, changing):
        self._position = "north"
        self._tick = 0
        self._changing = changing
        self._locations = {"sample-n": "north", "sample-s": "south"}
        self._versions = dict.fromkeys(self._locations, 0)
        self._activity = {}
        self._verified = {}
        self._events = []

    def view(self):
        visible, = [name for name, site in self._locations.items() if site == self._position]
        move = Candidate("MOVE", "south" if self._position == "north" else "north")
        status = self._activity.get(visible, "unopened")
        legal = [WAIT, THINK, REST, move, Candidate("OBSERVE", visible)]
        if status != "open":
            legal.append(Candidate("OPEN_CONCERN", visible))
        else:
            legal.append(Candidate("PAUSE_CONCERN", visible))
            if self._verified.get(visible) == self._versions[visible]:
                legal.append(Candidate("CLOSE_CONCERN", visible))
        obs = Event("world", "local_sample", visible, f"v{self._versions[visible]}/{status}")
        return View(obs, tuple(legal))

    def advance_world(self):
        """The evaluator sets fixed independent timings; policies see only local results."""
        self._tick += 1
        moments = {7: "sample-n", 13: "sample-s", 19: "sample-n"}
        if self._changing and self._tick in moments:
            name = moments[self._tick]
            self._versions[name] += 1
            self._events.append(ActivityEvent("independent_change", name, self._versions[name]))

    def apply(self, choice):
        view = self.view()
        current = next((candidate for candidate in view.candidates if candidate.id == choice), None)
        if current is None:
            raise ValueError("illegal choice")
        kind, target = current.kind, current.target
        version = self._versions.get(target, 0)
        if kind == "MOVE":
            self._position = target
        elif kind == "OPEN_CONCERN":
            self._activity[target] = "open"
            self._verified.pop(target, None)
        elif kind == "OBSERVE" and self._activity.get(target) == "open":
            self._verified[target] = version
        elif kind == "CLOSE_CONCERN":
            self._activity[target] = "closed"
        elif kind == "PAUSE_CONCERN":
            self._activity[target] = "paused"
        self._events.append(ActivityEvent(kind, target, version))

    def metrics(self):
        counts = Counter(event.kind for event in self._events)
        checks = [e for e in self._events if e.kind == "OBSERVE"]
        first_checks = {(event.target, event.version) for event in checks}
        return {"counts": counts, "distinct_checks": len(first_checks), "repeat_checks": len(checks) - len(first_checks)}


def activity_pilot(steps=24):
    def fixed_explore(view):
        order = ("CLOSE_CONCERN", "OPEN_CONCERN", "OBSERVE")
        allowed = {c.kind: c.id for c in view.candidates}
        return next((allowed[kind] for kind in order if kind in allowed), WAIT.id)

    result = {}
    for changing in (False, True):
        for label, policy in (("scripted_explore", fixed_explore), ("always_wait", lambda view: WAIT.id)):
            lab = Habitat(changing=changing)
            for _ in range(steps):
                lab.advance_world()
                lab.apply(policy(lab.view()))
            result[f"{label}/{'change' if changing else 'static'}"] = lab.metrics()
    return {"simulated_steps_per_arm": steps, "source": "synthetic_scripted_controls_only", "results": result}
