"""Blind action attribution on local Chromium pixels with unlabelled distraction."""
import json
import random
import shutil

from playwright.sync_api import sync_playwright

from agency import Agency
from frame_click import FrameClick
from practice_browser import screen


def trial(page, seed, mode):
    rng = random.Random(seed)
    locations = rng.sample(range(4), 3)
    agent = Agency(seed+11, 36)
    page.set_content("""<style>body{margin:0;background:#222}i{position:absolute;width:14px;
    height:14px;top:1px}button,button:focus,button:hover,button:active{appearance:none;position:absolute;left:0;top:32px;width:64px;height:16px;
    background:#444;border:0;outline:0}</style><button></button>
    <script>(()=>{
    const cells=Array.from({length:4},(_,i)=>{
      const e=document.createElement('i');e.style.left=(16*i+1)+'px';document.body.append(e);return e});
    window.reset=(k)=>{document.activeElement.blur();cells.forEach(e=>e.style.background=''); window.index=k};
    window.flash=k=>{if(k>=0)cells[k].style.background='#fff'};
    document.querySelector('button').onclick=()=>flash(window.index);
    })()</script>""")
    def capture():
        return 64, 48, screen(page).tobytes()
    gate = FrameClick(capture, page.mouse.click)
    trace = []
    with gate.watch_page(page):
        for i in range(36):
            target = -1 if mode=="disconnected" else locations[int(mode=="remapped" and i>=18)]
            page.evaluate("k=>reset(k)", target)
            before = screen(page)
            if agent.reference is not None and not (agent.reference == before).all():
                raise RuntimeError("unmatched baseline")
            request = agent.propose(before)
            status = "waited"
            if request["act"]:
                grant = gate.grant("local", (64, 48, before.tobytes()), (0, 32, 64, 48), 5)
                ticket = gate.propose("local", grant, 32, 40)
                status = gate.apply("local", ticket)
                if status != "acknowledged":
                    raise RuntimeError(status)
            page.evaluate("k=>flash(k)", locations[2])
            if mode == "independent" and i >= 18:
                page.evaluate("k=>flash(k)", locations[0])
            after = screen(page)
            if after[5, 16*locations[2]+5, 0] != 255:
                raise RuntimeError("independent event missing")
            outcome = agent.observe(status, after)
            predicted = request["predicted"]
            trace.append(dict(step=i+1, act=request["act"], outcome=outcome,
                              predicted=predicted, expected=target, independent=mode=="independent" and i>=18))
    return dict(mode=mode, seed=seed, changes=[r for r in trace if r["outcome"] in
                ("contingent","prediction_failed")], paused=sum(not r["act"] for r in trace),
                forecasts=sum(r["predicted"] is not None for r in trace),
                correct=sum(r["predicted"]==(0,r["expected"]) and not r["independent"] for r in trace),
                final=agent.expected, target=target, incidental=locations[2])


def run():
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=64,height=48), offline=True)
        try:
            return [trial(page, seed, mode) for seed in (79, 83) for mode in
                    ("stable", "disconnected", "remapped", "independent")]
        finally:
            browser.close()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
