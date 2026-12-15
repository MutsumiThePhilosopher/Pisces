"""An isolated continuation of the real-click task, with four authorized probes."""
from dataclasses import asdict
from random import Random
import sys

from n01.loan_extension import Renewal
from surface_evidence import Viewer,emit,guard


class Loans(Renewal):
    description = Renewal.show
    visit = Renewal.attempt

    def phases(self):
        rng = Random(self.seed)
        initial,possible = self.initial()
        for value in initial:
            yield "observe",[value]
        yield "discover",possible
        for _ in range(2):
            numbers = [str(x) for x in rng.sample(range(1000,9999),4)]
            a,b,c,d = numbers
            held = self.insert([(a,b,False,"东馆"),(c,c,True,"南馆"),(d,d,False,"东馆")])
            rng.shuffle(held)
            yield "apply",held


if __name__=="__main__":
    guard()
    experiments = Loans()
    experiments.seed = int(sys.argv[1])
    try:
        window = Viewer()
        emit("setup",asdict(experiments.problem))
        window.interact(experiments,"Renew loan")
        window.window.destroy()
        emit("complete",experiments.attempts)
    finally:
        experiments.close()
