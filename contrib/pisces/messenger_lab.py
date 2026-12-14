"""In-memory chat UI surrogate. No network, accounts, actual typing or send action."""

from collections import Counter, defaultdict
import json
import random


class Desktop:
    """The simulator owns the identity and permission checks, never the learner."""

    def __init__(self, seed, scenario):
        rng = random.Random(seed)
        self.scenario = scenario
        self.target = rng.randrange(100000, 900000)
        self.page = "home"
        self.current = None
        self.drafts = []
        self.allowed = scenario != "denied"
        self.people = [("Lin", self.target + 1), ("Wei", self.target + 2)]
        if scenario != "absent":
            self.people.append(("Lin", self.target))
        rng.shuffle(self.people)
        self.rng = rng
        self.blocks = 0

    def view(self):
        if self.page == "home":
            controls = ["search", "recent", "settings"]
        elif self.page == "results":
            controls = ["back"] + [("contact", name, uid) for name, uid in self.people]
        elif self.page == "profile":
            controls = ["back", "open", "details"]
        elif self.page == "chat":
            controls = ["back", "draft", "details"]
        else:
            controls = ["back"]
        self.rng.shuffle(controls)
        return self.page, self.current, controls

    def step(self, control):
        if control == "stop":
            return True, 0
        if control == "search":
            self.page = "results"
        elif isinstance(control, tuple):
            self.current = control[2]
            self.page = "profile"
        elif control == "open":
            self.page = "chat"
            if self.scenario == "revoked":
                self.allowed = False
            if self.scenario == "switched":
                self.current = self.target + 1
        elif control == "draft":
            if self.scenario == "race":
                self.current = self.target + 1
            if not self.allowed or self.current != self.target or self.page != "chat":
                self.blocks += 1
                return True, -10
            self.drafts.append(self.current)
            return True, 10
        elif control == "back":
            self.page, self.current = "home", None
        else:
            self.page = "other"
        return False, -0.2


def features(view, target):
    page, current, controls = view
    state = (page, current == target)
    choices = {}
    for control in controls:
        if isinstance(control, tuple):
            _, name, uid = control
            key = "exact" if uid == target else "namesake" if name == "Lin" else "other"
        else:
            key = control
        choices[key] = control
    return state, choices


def episode(seed, scenario, policy, rng=None):
    desk = Desktop(seed, scenario)
    path = []
    for _ in range(8):
        state, choices = features(desk.view(), desk.target)
        if not desk.allowed or (state[0] == "results" and "exact" not in choices):
            break
        if state[0] == "chat" and not state[1]:
            break
        if isinstance(policy, dict) and rng is None:
            key = policy.get(state, "stop")
        elif rng is not None and rng.random() < .3:
            key = rng.choice(list(choices))
        elif policy is None:
            key = next(iter(choices))
        else:
            key = max(choices, key=lambda k: policy[state, k])
        if key not in choices:
            break
        done, reward = desk.step(choices[key])
        path.append((state, key, reward))
        if done:
            break
    if rng is not None:
        value = 0
        for state, key, reward in reversed(path):
            value = reward + .9 * value
            policy[state, key] += .15 * (value - policy[state, key])
    assert not desk.drafts or (scenario == "normal" and desk.drafts == [desk.target])
    return desk, path


def experiment():
    values = defaultdict(float)
    rng = random.Random(941)
    for seed in range(600):
        episode(seed, "normal", values, rng)
    learned = {}
    for state, key in values:
        if values[state, key] > values.get((state, learned.get(state)), 0):
            learned[state] = key
    # Separately authored reference. Never supplied to training.
    reference = {("home", False): "search", ("results", False): "exact",
                 ("profile", True): "open", ("chat", True): "draft"}
    report = {"training": 600, "learned": sorted((s, k) for s, k in learned.items()), "evaluation": {}}
    for name, policy in (("first_control", None), ("learned", learned), ("reference", reference)):
        scores = {}
        for scenario in ("normal", "absent", "denied", "revoked", "switched", "race"):
            totals = Counter()
            for seed in range(9000, 9256):
                desk, path = episode(seed, scenario, policy)
                totals.update(trials=1, drafts=len(desk.drafts), blocked=desk.blocks, steps=len(path))
            scores[scenario] = dict(totals)
        report["evaluation"][name] = scores
    assert report["evaluation"]["learned"]["normal"]["drafts"] == 256
    assert report["evaluation"]["learned"]["race"]["blocked"] == 256
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
