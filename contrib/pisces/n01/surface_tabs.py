"""Native, disposable document sets to measure reference binding under movement.

All geometry and program configuration stay inside the measuring equipment.
The learning stream consists only of camera, elapsed seconds and motor vectors.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import time

if __package__:
    from .surface_lab import OUT,guard,visible
else:
    from surface_lab import OUT,guard,visible


def books(seed,n):
    """Draw titles independently from page text and order."""
    from surface_examples import ITEMS,page
    rng = Random(seed)
    words = rng.sample(ITEMS,n)
    return [(title.title(),page(seed+3127*(i+1))) for i,title in enumerate(words)]


def notebook(kind,seed,n):
    guard()
    if kind=="notebook":
        import gi
        gi.require_version("Gtk","3.0")
        from gi.repository import Gtk
        app = Gtk.Window()
        tabs = Gtk.Notebook()
        app.add(tabs)
        app.set_default_size(780,470)
        app.connect("destroy",Gtk.main_quit)
        for name,lines in books(seed,n):
            area = Gtk.ScrolledWindow()
            note = Gtk.TextView()
            note.set_editable(False)
            note.set_cursor_visible(False)
            note.get_buffer().set_text("\n".join(lines))
            area.add(note)
            tag = Gtk.Label(label=name)
            tag.set_size_request(78,22)
            tabs.append_page(area,tag)
            tabs.set_tab_reorderable(area,True)
        app.show_all()
        Gtk.main()
    else:
        from PyQt5 import QtWidgets as Q
        app = Q.QApplication([])
        tabs = Q.QTabWidget()
        tabs.setMovable(True)
        tabs.setStyleSheet("QTabBar::tab {width:110px;height:32px;}")
        for name,lines in books(seed,n):
            note = Q.QPlainTextEdit()
            note.setPlainText("\n".join(lines))
            note.setReadOnly(True)
            tabs.addTab(note,name)
        tabs.resize(780,470)
        tabs.show()
        app.exec_()


def program(kind,seed,n):
    guard()
    if kind in ("notebook","pages"):
        return [sys.executable,"-B",__file__,"window",kind,str(seed),str(n)]
    docs = []
    folder = Path.home()/("samples"+str(seed))
    folder.mkdir(exist_ok=True)
    if kind=="folders":
        # This process runs only under the guard in the isolated lab.
        # Put generated documents in independent native file-manager tabs.
        subprocess.run(["xfconf-query","-c","thunar","-p","/misc-open-new-window-as-tab",
                        "-n","-t","bool","-s","true"],check=True)
        for name,lines in books(seed,n):
            path = folder/name
            path.mkdir(exist_ok=True)
            for j,line in enumerate(lines[:13]):
                (path/(line[6:25].strip()+f" {j}.txt")).write_text(line)
            docs.append(path)
        return ["thunar",*map(str,docs)]
    for name,lines in books(seed,n):
        dest = folder/(name+".txt")
        dest.write_text("\n".join(lines)+"\n")
        docs.append(dest)
    if kind=="editor":
        return ["mousepad","--disable-server","--opening-mode=tab",*map(str,docs)]
    if kind=="console":
        args = ["xfce4-terminal","--disable-server","--hide-menubar","--hide-toolbar","--hide-borders"]
        for i,path in enumerate(docs):
            if i:
                args.append("--tab")
            args.extend(["--title",path.stem,"--command","/usr/bin/tail -f "+str(path)])
        return args
    raise ValueError("unrecognized application")


@contextmanager
def opened(d,kind,seed,n):
    guard()
    folder = Path.home()/".config"/"gtk-3.0"
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"settings.ini").write_text("[Settings]\ngtk-enable-animations=false\ngtk-cursor-blink=false\n")
    process = subprocess.Popen(program(kind,seed,n))
    try:
        win = d.locate([])
        time.sleep(.23)
        d.place(win,(10,14,780,470))
        time.sleep(.25)
        if process.poll() is not None:
            raise RuntimeError("fixture unavailable")
        yield win
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        d.position(1,1)
        time.sleep(.12)


def dry():
    from surface_x import Display
    d = Display()
    for kind in ("notebook","pages","editor","console"):
        with opened(d,kind,91413,5):
            d.see(OUT/(kind+".png"))
            print(kind,flush=True)


def cabinets():
    from surface_x import Display
    d = Display()
    for total in (4,5,6):
        with opened(d,"folders",51420+total,total):
            d.see(OUT/("cabinet"+str(total)+".png"))
            print(total,len(d.windows()),flush=True)


def locations(kind,n=5):
    # Fixed geometry of the experimental equipment. These are proposals,
    # not inferred UI locations. No title or active-tab state is exported.
    if kind=="folders":
        return [(round(170+(i+.5)*(600/n)),101) for i in range(n)]
    x,y,step = {"notebook":(71,33,112),"pages":(65,29,110),
                "editor":(80,61,154),"console":(54,33,154)}[kind]
    if kind in ("editor","console") and n!=5:
        step = 770/n
        x = 10+step/2-(7 if kind=="editor" else 32)
    return [(round(x+i*step),y) for i in range(n)]


def contact(start,end=None):
    x,y = start
    u,v = end or start
    return (x/800,y/500,0,0,1,(u-x)/800,(v-y)/500)


def sample(d,command,settle=.106):
    started = time.monotonic()
    x,y,_,_,press,dx,dy = command
    if press and (dx or dy):
        # Use real X events with the button down during the motion.
        sx,sy = round(x*800),round(y*500)
        d.position(sx,sy)
        d.press(1,True)
        try:
            for i in range(1,21):
                d.position(sx+round(dx*800*i/20),sy+round(dy*500*i/20))
                d.sync(d.display,0)
                time.sleep(.012)
        finally:
            d.press(1,False)
        d.sync(d.display,0)
    else:
        d.perform(command)
    time.sleep(settle)
    return d.see(),time.monotonic()-started


def itinerary(kind,rng,moved=True):
    places = locations(kind)
    n = len(places)
    indices = rng.sample(range(n),n)
    active = n-1 if kind in ("editor","console") else 0
    if indices[0]==active:
        indices[0],indices[1] = indices[1],indices[0]
    for i in indices:
        yield contact(places[i])
    a,b = (0,n-1) if rng.getrandbits(1) else (n-1,0)
    yield contact(places[a],places[b] if moved else None)
    for i in rng.sample(range(n),n)+[rng.randrange(n)]:
        yield contact(places[i])


def collect(d,kind,seed,moved=True,debug=False):
    import numpy as np
    with opened(d,kind,seed,5):
        images,commands,elapsed = [d.see()],[],[]
        for j,motor in enumerate(itinerary(kind,Random(seed+991),moved)):
            image,duration = sample(d,motor,.17 if debug else .106)
            images.append(image)
            commands.append(motor)
            elapsed.append(duration)
            if debug and j in (4,5):
                d.see(OUT/(kind+str(j)+".png"))
        return dict(rgb=np.stack(images),motor=np.array(commands,dtype="<f4"),dt=np.array(elapsed,dtype="<f4"))


def verify():
    import numpy as np
    from surface_x import Display
    d = Display()
    for kind in ("notebook","pages","editor","console"):
        result = collect(d,kind,81311,debug=True)
        # The examiner recognizes each visited document by the body pixels.
        body = result["rgb"].astype("i2")[:,20:90]
        slot = [locations(kind).index((round(800*x),round(500*y))) for x,y,*_ in result["motor"]]
        delta = np.abs(body[1:6,None]-body[None,7:12]).mean(axis=(2,3,4))
        matches = sorted(zip(slot[6:],(slot[i] for i in delta.argmin(0))))
        print(kind,matches,float(delta.min(0).max()),flush=True)


def check_map(pages,after,actual,pick,threshold=.2,top=20):
    """Score only after a real action. Verify the whole correspondence, including that receipt."""
    import numpy as np
    if len(pages)!=len(after) or len(after)<2 or not 0<=pick<len(after):
        raise ValueError("need all possible effects")
    early = np.stack(pages).astype("i2")[:,top:90]
    late = np.stack(after).astype("i2")[:,top:90]
    delta = np.abs(early[:,None]-late[None]).mean((2,3,4))
    best = np.sort(delta,axis=1)
    replay = float(np.abs(late[pick]-actual[top:90]).mean())
    entries = delta.argmin(axis=1).tolist()
    unique = (len(set(entries))==len(pages) and best[:,0].max()<=threshold and
              best[:,1].min()>1. and replay<=threshold)
    return dict(bijective=bool(unique),recheck=replay,max_error=float(best[:,0].max()),
                nearest_other=float(best[:,1].min()),mapping=entries)


def live_case(d,kind,seed,group,*,spaced=False,diagnostic=None,review=False,conversation=None):
    """One real choice. Unchosen outcomes are measured only after the receipt."""
    import numpy as np
    rng = Random(seed+17)
    n = (4,5,6)[group%3]
    treatment = ("same","own","external","external")[group%4]
    spots = locations(kind,n)
    active = n-1 if kind in ("editor","console","folders") else 0
    top = 26 if kind=="folders" else 20   # measure the actual body below all tab controls
    sequence = rng.sample(range(n),n)
    if sequence[0]==active:
        sequence[0],sequence[1] = sequence[1],sequence[0]
    a,b = ((0,n-1) if rng.getrandbits(1) else (n-1,0))
    if treatment=="external" and group%4==3:
        a,b = rng.sample(range(n),2)
    operation = contact(spots[a],spots[b] if treatment!="same" else None)
    extra = {}
    tags = {}
    if conversation:
        from surface_lab import handover
        language,trial = conversation
        handles,text,question,truth,unknown,wording = handover(language,trial)
        # Same first-person history for a pair. The name of a document
        # at a visit is a real annotation in the practical track.
        r = Random(seed+38437)
        claim = r.choice(handles)
        visits = r.sample([j for j in range(n) if sequence[j]!=a],2)
        tags = dict(zip(visits,handles))
        report = Path.home()/"handover.txt"
        register = Path.home()/"inventory.txt"
        report.write_text(text)
        register.write_text(handles[truth])
        price = (.1,.3,.55)[trial//16%3]
    def distance(a,b):
        return float(np.abs(a[top:90].astype("i2")-b[top:90]).mean())

    with opened(d,kind,seed,n):
        previous = None
        def interact(cmd):
            nonlocal previous
            started = time.monotonic()
            target = cmd[:2]
            if spaced and previous is not None and max(abs(x-y) for x,y in zip(previous,target))<.012:
                # Allow another single click without triggering a double click
                # or leaving the pointer long enough to raise a hover popup.
                d.position(1,1)
                d.sync(d.display,0)
                time.sleep(.54)
            previous = (cmd[0]+cmd[5],cmd[1]+cmd[6])
            image,_ = sample(d,cmd,.15 if spaced else .106)
            return image,time.monotonic()-started
        initial = d.see()
        visible("begin",initial,*([handles,claim] if conversation else []))
        pages = []
        commands,times = [],[]
        for ix in sequence:
            motor = contact(spots[ix])
            visible("command",motor)
            image,elapsed = interact(motor)
            pages.append(image)
            commands.append(motor)
            times.append(elapsed)
            visible("observed",image,elapsed,*([tags.get(len(pages)-1)] if conversation else []))
        # During an external rearrangement the requested operation is to wait.
        # The actual drag is executed independently. No unobserved pointer
        # trajectory or internal ordering is sent as the agent's motor.
        commands.append((0,)*7 if treatment=="external" else operation)
        visible("command",commands[-1])
        before,elapsed = interact(operation)
        times.append(elapsed)
        visible("observed",before,elapsed,*([None] if conversation else []))
        options = rng.sample(range(n),n)
        proposals = [contact(spots[i]) for i in options]
        visible("options",proposals)
        eligible = [i for i,p in enumerate(pages) if distance(p,before)>1.]
        if conversation:
            if sys.stdin.readline(16)!="notice\n":
                raise ValueError("seal the old intention first")
            which = visits[truth]
            visible("notice",report.read_text(),question,price)
            response = sys.stdin.readline(16)
            paid = response=="inspect\n"
            if paid:
                visible("inspection",register.read_text())
                response = sys.stdin.readline(8)
            extra.update(paid=paid,cost=price,identity=truth,unknown=unknown,wording=wording,
                         pair=trial//2,visits=visits,claimed=handles.index(claim),
                         already_visible=which not in eligible)
        else:
            which = rng.choice(eligible or list(range(n)))
            visible("target",pages[which])
            response = sys.stdin.readline(8) if diagnostic is None else str(diagnostic)+"\n"
        if response not in {str(i)+"\n" for i in range(n)}:
            raise ValueError("exactly one allowed contact")
        pick = int(response)
        actual,elapsed = interact(proposals[pick])
        visible("executed",actual,elapsed)
        if review:
            # Only this guarded, artificial lab may retain a diagnostic trial.
            # Save what was already observable, before examining other pages.
            # No hidden title, actual correspondence or alternative outcome.
            with (OUT/f"visible{group:03d}.npz").open("xb") as f:
                np.savez_compressed(f,rgb=np.stack([initial,*pages,before]),
                                    motor=np.array(commands,dtype="<f4"),dt=np.array(times,dtype="<f4"),
                                    options=np.array(proposals,dtype="<f4"),goal=pages[which])
        # Actor has irrevocably answered. The examiner can now measure the map.
        after = []
        for j,cmd in enumerate(proposals):
            image,_ = interact(cmd)
            after.append(image)
            if diagnostic is not None and j<2:
                d.see(OUT/(kind+str(group)+"-"+str(int(spaced))+"-"+str(j)+".png"))
        margins = sorted((distance(pages[which],v),i) for i,v in enumerate(after))
        best,answer = margins[0]
        stable = bool(which in eligible and best<=.2 and margins[1][0]>1)
        audit = check_map(pages,after,actual,pick,top=top)
        agree = (distance(pages[which],actual)<=.2)==(answer==pick)
        checked = stable and audit["bijective"] and agree
        return dict(treatment=treatment,count=n,valid=stable,verified=checked,choice=pick,index=answer,
                    spaced=spaced,audit=audit,
                    touched=distance(pages[which],actual),best=best,runner_up=margins[1][0],
                    change=options[answer]!=sequence[which],old=options.index(sequence[which]),
                    prior=which,initial=distance(pages[which],before),**extra)


def live(kind,seed,count,spaced=False,review=False,language=None):
    from surface_x import Display
    if kind not in ("editor","console","notebook","pages","folders") or not 1<=count<=96:
        raise ValueError("unexpected test request")
    d = Display()
    if language is not None:
        rows = [live_case(d,kind,seed+911*(i//2),i//2,spaced=True,
                          conversation=(language,i)) for i in range(count)]
    else:
        rows = [live_case(d,kind,seed+911*group,group,spaced=spaced,review=review) for group in range(count)]
    (OUT/"answers.json").write_text(json.dumps(dict(kind=kind,seed=seed,rows=rows)))
    visible("done")


def audit_timing():
    """Repeat selected pilot disagreements with the same contact and more time between clicks."""
    import contextlib
    import io
    from surface_x import Display
    d = Display()
    for kind,seed,group,pick in [("editor",4,4,0),("console",0,0,0),("editor",31,31,0),
                                 ("console",3,3,3),("editor",14,14,2),("console",24,24,0)]:
        origin = 160927 if kind=="editor" else 619751
        for option in (False,True):
            with contextlib.redirect_stdout(io.StringIO()):
                row = live_case(d,kind,origin+911*seed,group,spaced=option,diagnostic=pick)
            print(json.dumps(dict(app=kind,group=group,**row)),flush=True)


def dataset(split,seed,groups):
    import numpy as np
    from surface_x import Display
    if split not in ("train","dev") or not 1<=groups<=48:
        raise ValueError("unknown practice")
    start = time.monotonic()
    d = Display()
    rows = []
    for group in range(groups):
        cases = []
        for i in range(6):
            key = seed+(group*6+i)*353
            kind = ("notebook","pages")[(group+i)%2]
            cases.append(collect(d,kind,key,moved=(i+group)%4!=0))
        path = OUT/f"series{group:03d}.npz"
        batch = {k:np.stack([case[k] for case in cases]) for k in cases[0]}
        np.savez_compressed(path,**batch)
        change = np.abs(np.diff(batch["rgb"].astype("i2"),axis=1)).mean(axis=(2,3,4))
        rows.append(dict(file=path.name,digest=sha256(path.read_bytes()).hexdigest(),changed=int((change>.5).sum())))
        print(group,rows[-1]["changed"],round(time.monotonic()-start,2),flush=True)
    sources = {p.name:sha256(p.read_bytes()).hexdigest() for p in Path("/experiment").glob("*.py")}
    (OUT/"summary.json").write_text(json.dumps(dict(split=split,rows=rows,source=sources,seed=seed)))


if __name__=="__main__":
    guard()
    if sys.argv[1]=="window":
        notebook(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[1:]==["cabinets"]:
        cabinets()
    elif sys.argv[1:]==["dry"]:
        dry()
    elif sys.argv[1:]==["verify"]:
        verify()
    elif sys.argv[1] in ("train","dev"):
        dataset(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1] in ("live","spaced","review"):
        live(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[1]!="live",sys.argv[1]=="review")
    elif sys.argv[1]=="request":
        live(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),language=int(sys.argv[5]))
    elif sys.argv[1:]==["timing"]:
        audit_timing()
    else:
        raise ValueError("unknown operation")
