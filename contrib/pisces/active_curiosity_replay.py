"""Local buttons advance independent sequences only when clicked."""

import hashlib
import json
import random
import shutil

import numpy as np
from playwright.sync_api import sync_playwright

from active_curiosity import ActiveCuriosity
from practice_browser import screen


def trial(page, seed, swap=False, cost=.135, shuffled=False, reversal=False, budget=16):
    rng = random.Random(seed)
    positions = list(range(3))
    rng.shuffle(positions)
    familiar, novel, noise = positions
    if swap:
        familiar, novel = novel, familiar
    pattern = [0,0,1,1]*8
    sequences = [pattern.copy() for _ in positions]
    sequences[noise] = [rng.randrange(2) for _ in pattern]
    if shuffled:
        rng.shuffle(sequences[novel])
    if reversal:
        sequences[novel][16:] = [1-x for x in pattern[16:]]
    # Render a two-state palette and draw all previews from these exact pixels.
    page.set_content('<style>body{margin:0;background:#19384a}div{width:64px;height:64px;background:#eeaa44}</style><div></div>')
    palette = screen(page)
    colors = [palette[:,64:128], palette[:,:64]]
    agent = ActiveCuriosity(range(3), budget, tile=64)
    for _ in range(32):
        for x in pattern[:4]:
            agent.preview(familiar, colors[x])
    buttons = []
    for key, values in enumerate(sequences):
        for x in values[:16]:
            agent.preview(key, colors[x])
        buttons.append(f'<button data-bits="{"".join(map(str,values[15:]))}"></button>')
    page.set_content("""<style>body{margin:0;display:flex}
    button{width:64px;height:64px;border:none;outline:none;background:#19384a}
    button.on{background:#eeaa44}</style>""" + "".join(buttons) + """
    <script>for(const b of document.querySelectorAll('button')){
      let n=0;
      function render(){b.classList.toggle('on', b.dataset.bits[n]==='1')}
      b.onclick=()=>{n++;render()}; render()
    }</script>""")
    initial = screen(page)
    for key, values in enumerate(sequences):
        if not np.array_equal(initial[:,64*key:64*(key+1)], colors[values[15]]):
            raise RuntimeError("preview mismatch")
    trace = []
    while (ask := agent.request(cost)) is not None:
        i = ask["source"]
        page.mouse.click(64*i+32, 32)
        frame = screen(page)[:,64*i:64*(i+1)]
        checked = agent.receive(ask, frame)
        trace.append([i, ask["value"], ask["predicted"], checked["actual"]])
    return dict(initial=hashlib.sha256(initial.tobytes()).hexdigest(), familiar=familiar,
                novel=novel, noise=noise, trace=trace, remaining=agent.remaining)


def run():
    with sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        page = browser.new_page(viewport=dict(width=192, height=64), offline=True)
        result = {arm:[trial(page, seed, **params) for seed in range(18,24)]
                  for arm,params in (("normal",{}), ("swap",dict(swap=True)),
                                     ("cost",dict(cost=.25)), ("shuffle",dict(shuffled=True)),
                                     ("reversal",dict(reversal=True)), ("limited",dict(budget=2)))}
        browser.close()
        return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
