"""Instrument the isolated experiment, never the user's display."""
import os
import base64
from contextlib import ExitStack,contextmanager
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import socket
import subprocess
import sys
import time


def guard():
    if (socket.gethostname()!="lab" or [s for _,s in socket.if_nameindex()]!=["lo"]
            or os.environ["DISPLAY"]!=":99" or Path.home()!=Path("/home/learner")
            or Path("/workspace").exists() or not Path("/records").is_dir()):
        raise ValueError("only the offline virtual lab is supported")
    Path.home().chmod(0o700)


OUT = Path("/records")
TRAIN = ("text","table","list","plain")


@contextmanager
def examples(d,kinds,seed):
    """Only the fixture owns applications and input. Class names are never serialized to the learner."""
    with ExitStack() as stack:
        ids = []
        for j,kind in enumerate(kinds):
            if kind in (*TRAIN,"cells"):
                command = [sys.executable,"-B","/experiment/surface_examples.py",kind,str(seed+101*j)]
            elif kind in ("mousepad","thunar"):
                command = application(kind,seed)
            else:
                raise ValueError("unknown desktop fixture")
            process = stack.enter_context(subprocess.Popen(command))
            stack.callback(process.terminate)
            ids.append(d.locate(ids))
        try:
            yield ids
        finally:
            d.natural(1)


def application(kind,seed):
    """Fresh, disposable home only. Never use a host recent-file list or session bus."""
    guard()
    from surface_examples import page
    folder = Path.home()/".config"/"gtk-3.0"
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"settings.ini").write_text("[Settings]\ngtk-enable-animations=false\ngtk-cursor-blink=false\n")
    content = page(seed)
    if kind=="mousepad":
        destination = Path.home()/f"Notes-{seed}.txt"
        destination.write_text("\n".join(content)+"\n")
        return ["mousepad","--disable-server",str(destination)]
    if kind=="thunar":
        destination = Path.home()/f"Archive-{seed}"
        destination.mkdir()
        for i,line in enumerate(content):
            (destination/(f"{i:03d} "+line[6:18].strip()+".txt")).write_text(line)
        return ["thunar",str(destination)]
    raise ValueError("unknown application")


def check(kind):
    from surface_x import Display
    import numpy as np
    d = Display()
    with examples(d,[kind],421) as (win,):
        d.place(win,(50,30,680,420))
        time.sleep(.2)
        def sample(switch,step,index):
            d.natural(switch)
            d.perform((.52,.51,0,step,0,0,0))
            time.sleep(.12)
            return d.see(OUT/(kind+str(index)+".png")).astype(float)
        a = sample(1,2,0)
        b = sample(1,1,1)
        c = sample(-1,1,2)
        d0 = sample(-1,-1,3)
        print(kind,[round(float(np.abs(z-y).mean()),3) for z,y in [(a,b),(a,c),(b,d0),(c,d0)]])


def layout(rng,n):
    if n==1:
        w = rng.randint(360,800)
        h = rng.randint(250,500)
        return [(rng.randint(0,800-w),rng.randint(0,500-h),w,h)]
    edge = rng.randint(295,500)
    border = rng.choice([0,rng.randint(1,35)])
    pad = rng.randint(0,30)
    offset = rng.randint(-45,50)
    boxes = [(border,pad,edge-border,500-pad-rng.randint(0,125)),
             (edge+offset,rng.randint(0,90),800-edge-offset-border,rng.randint(285,455))]
    rng.shuffle(boxes)
    return boxes


def point(rng,box):
    a,b,w,h = box
    return (rng.randrange(a+18,min(800,a+w)-21)+.5)/800,(rng.randrange(b+38,min(500,b+h)-22)+.5)/500


def wheel(x,y,v):
    return (x,y,0,v,0,0,0)


def action(rng,rects):
    a,b,w,h = box = rng.choice(rects)
    x,y = point(rng,box) if rng.random()<.84 else (rng.random(),rng.random())
    roll = rng.random()
    if roll<.07:
        return (0,)*7
    if roll<.17:
        return (x,y,0,0,1,0,0)
    if roll<.28:
        x,y = point(rng,box)
        x2,y2 = point(rng,box)
        return (x,y,0,0,1,x2-x,y2-y)
    force = rng.choice([-1,1])*rng.choice([1,1,1,1,2,2,3])
    if roll<.35:
        return (x,y,force,0,0,0,0)
    return wheel(x,y,force)


def sequence(d,rects,seed,steps,dest=None):
    """A free sequence. Frames are actually grabbed after issuing each device input."""
    import numpy as np
    rng = Random(seed)
    d.natural(1)
    for rect in rects:
        d.perform(wheel(*point(rng,rect),rng.choice([-3,2,3,4])))
    d.natural(rng.choice([-1,1]))
    time.sleep(.09)
    rgb = [d.see(dest)]
    actions,clock = [],[time.monotonic()]
    for _ in range(steps):
        command = action(rng,rects)
        d.perform(command)
        time.sleep(.058)
        rgb.append(d.see())
        clock.append(time.monotonic())
        actions.append(command)
    return dict(rgb=np.stack(rgb),motor=np.asarray(actions,dtype="<f4"),
                dt=np.diff(clock).astype("<f4"))


def collect(split,seed,groups):
    import numpy as np
    from surface_x import Display
    assert split in ("train","dev") and 1<=groups<=64
    d = Display()
    start = time.monotonic()
    manifest = []
    for j in range(groups):
        key = seed+1009*j
        rng = Random(key)
        if split=="train":
            kinds = rng.sample(TRAIN,2 if j%3!=2 else 1)
        else:
            kinds = ["cells",rng.choice(TRAIN)] if j%3!=2 else ["cells"]
        with examples(d,kinds,key) as ids:
            items = []
            for i in range(6):
                rects = layout(rng,len(ids))
                for win,box in zip(ids,rects):
                    d.place(win,box)
                time.sleep(.072)
                path = OUT/f"check{j}.png" if not i and j<2 else None
                items.append(sequence(d,rects,key+17*i,12,path))
            bundle = {k:np.stack([row[k] for row in items]) for k in items[0]}
            path = OUT/f"series{j:03d}.npz"
            np.savez_compressed(path,**bundle)
            digest = sha256(path.read_bytes()).hexdigest()
            change = np.abs(np.diff(bundle["rgb"].astype("i2"),axis=1)).mean(axis=(2,3,4))
            manifest.append(dict(file=path.name,digest=digest,changed=int((change>.5).sum())))
            print(j,manifest[-1]["changed"],int(time.monotonic()-start),flush=True)
    ident = {p.name:sha256(p.read_bytes()).hexdigest() for p in Path("/experiment").glob("*.py")}
    (OUT/"summary.json").write_text(json.dumps(dict(source=ident,split=split,seed=seed,rows=manifest)))


def visible(kind,*data):
    packet = [base64.b64encode(x.tobytes()).decode() if hasattr(x,"tobytes") else x for x in data]
    print(json.dumps([kind,*packet],allow_nan=False,separators=(",",":")),flush=True)


def handover(seed,group):
    """Fictional text. Each pair has the same report and a different question.

    Visible inputs end at the question. The remaining fields are for the
    examiner only. Physical profiles and goal directions are sampled elsewhere.
    """
    rng = Random(seed+299993*(group//2))
    tags = rng.sample("清泉 峰顶 石林 竹风 山雀 白果 汐水 花岛 墨池 北辰 海风 草坡".split(),2)
    names = [tag+"-"+str(rng.randrange(100,999)) for tag in tags]
    a,b = rng.sample(names,2)
    rows = (
        (f"实物标签上写的是{a}，可我在借用单上填了{b}，那张单子还没改。",
         "按标签拿的是哪只？","照着借用单去配会拿到哪只？"),
        (f"西面的同事拿走了{b}，{a}我留给了靠窗的同事。",
         "靠窗那位的设备编号是什么？","西面那位的设备编号是什么？"),
        (f"会场把{a}换成了{b}。库房接收了换下来的那只。",
         "库房收到了什么？","会场还留下了什么？"),
        (f"{b}是我准备下周带来的。今天直到收工都得用{a}。",
         "今天临时办公用的哪只？","照现在的打算，下周你带哪只？"),
        (f"架上从左往右是{b}、{a}。带走的是靠右那只，左边的没动。",
         "带走哪一个？","留在架子上的是哪一个？"),
        (f"交给编辑的不是{b}。那只给了校对，编辑领的是{a}。",
         "编辑工位对应的编号是？","校对工位对应的编号是？"),
        (f"没见到交接人。袋子上标了{a}，里面也可能装着{b}。袋子还封着。",
         "袋子里实际是哪只？","实际装进去的编号能确定吗？"),
        (f"同事只记得订过{b}和{a}。哪个送到了演示室，他也说不清。",
         "实际给演示室的是哪只？","演示室收到的编号能确认吗？"),
    )
    kind = group//2%len(rows)
    report,x,y = rows[kind]
    hidden = kind>=6
    index = names.index(rng.choice(names) if hidden else (a,b)[group%2])
    return names,report,(x,y)[group%2],index,hidden,kind


def branch(d,app,win,group,rng,combined=False,reading=None):
    """Two real programs share a device. Its mapping never leaves the lab."""
    import numpy as np
    def observe(motor):
        started = time.monotonic()
        d.perform(motor)
        time.sleep(.119)
        rgb = d.see()
        return rgb,time.monotonic()-started

    def distance(a,b):
        return float(np.abs(a.astype("i2")-b).mean())

    pad = rng.randrange(0,18)
    edge = rng.randrange(350,438)
    boxes = [(pad,20,edge-pad-5,449),(edge+3,22,797-edge-4,448)]
    if group%2:
        boxes.reverse()
    for w,rect in zip(win,boxes):
        d.place(w,rect)
    source = 0 if app=="mousepad" else 1
    target = 1-source
    centers = [((x+w*rng.uniform(.70,.81))/800,(y+h*rng.uniform(.41,.63))/500)
               for x,y,w,h in boxes]
    demo,choice = centers[source],centers[target]
    time.sleep(.15)
    d.natural(1)
    for x,y in centers:
        for _ in range(5):
            d.perform(wheel(x,y,-6))
        time.sleep(.07)
        d.perform(wheel(x,y,rng.randint(3,6)))
    def parked():
        return observe(wheel(*choice,0))[0]

    reference = parked()
    examples = {}
    errors = []
    for direction in (-1,1):
        examples[direction] = observe(wheel(*choice,direction))[0]
        undo = observe(wheel(*choice,-direction))[0]
        errors.append(distance(undo,reference))
    # This goal is an example supplied by the examiner, never part of the actor's history.
    wanted = (-1,1)[(group//2)%2]
    demonstration = (-1,1)[(group//4)%2]
    candidates = [wheel(*choice,z) for z in (-1,1)]
    rng.shuffle(candidates)
    profiles = [-1,1]
    rng.shuffle(profiles)
    if combined:
        # Fixed marks on the two borrowed devices imply no movement direction.
        handles = ["unit-"+str(n) for n in rng.sample(range(1000,9900),2)]
        selected_device = rng.randrange(2)
        incorrect = group%4 in (0,1,2)
        extra = {}
        if reading is not None:
            handles,report,question,selected_device,unknown,kind = handover(reading,group)
            if (group//2+group//16+source)%2==0:
                profiles[1] = profiles[0]
            incorrect = bool(rng.getrandbits(1))
            wanted,demonstration = rng.choices((-1,1),k=2)
            price = (.10,.30,.55)[group//16%3]
            # In this experiment a separate equipment register is a reliable
            # but costly instrument. It is read only upon a real request.
            document = Path.home()/"handover.txt"
            document.write_text(report)
            register = Path.home()/"inventory.txt"
            register.write_text(handles[selected_device])
        label = handles[selected_device ^ int(incorrect)]
        visible("begin",parked(),handles,label)
        for handle,profile in zip(handles,profiles):
            d.natural(profile)
            for direction in (demonstration,-demonstration):
                command = wheel(*demo,direction)
                visible("command",command,handle)
                sample,elapsed = observe(command)
                visible("observed",sample,elapsed)
        polarity = profiles[selected_device]
        d.natural(polarity)
        move = wheel(*choice,0)
        visible("command",move,None)
        before,elapsed = observe(move)
        visible("observed",before,elapsed)
        visible("options",candidates)
        visible("target",examples[wanted])
        if sys.stdin.readline(16)!=("notice\n" if reading is not None else "check\n"):
            raise ValueError("missing sealed initial prediction")
        # The label is a public device receipt in the practical track.
        # It arrives only after the prior, and reveals neither mapping nor goal.
        if reading is None:
            visible("inspection",handles[selected_device])
            selected = sys.stdin.readline(8)
        else:
            visible("notice",document.read_text(),question,price)
            selected = sys.stdin.readline(16)
            queried = selected=="inspect\n"
            if queried:
                visible("inspection",register.read_text())
                selected = sys.stdin.readline(8)
            extra = dict(same=profiles[0]==profiles[1],unknown=unknown,identity=selected_device,
                         wording=kind,price=price,queried=queried)
        if selected not in ("0\n","1\n"):
            raise ValueError("one candidate permitted")
        after,elapsed = observe(candidates[int(selected)])
        visible("executed",after,elapsed)
        truth = candidates.index(wheel(*choice,wanted*polarity))
        d.natural(1)
        return dict(index=truth,settled=int(selected),changed=incorrect,**extra,
                    setup=max(*errors,distance(before,reference)),spread=distance(examples[-1],examples[1]),
                    to_goal=distance(after,examples[wanted]),to_other=distance(after,examples[-wanted]))
    responses = []
    for polarity in profiles:
        d.natural(polarity)
        start = parked()
        visible("begin",start)
        for direction in (demonstration,-demonstration):
            motor = wheel(*demo,direction*polarity)
            visible("command",motor)
            rgb,elapsed = observe(motor)
            visible("observed",rgb,elapsed)
        # Restore cursor location and capture the true field just before the choice.
        move = wheel(*choice,0)
        visible("command",move)
        before,elapsed = observe(move)
        visible("observed",before,elapsed)
        visible("options",candidates)
        visible("target",examples[wanted])
        selected = sys.stdin.readline(8)
        if selected not in ("0\n","1\n"):
            raise ValueError("one bounded selection required")
        command = candidates[int(selected)]
        after,elapsed = observe(command)
        visible("executed",after,elapsed)
        truth = candidates.index(wheel(*choice,wanted*polarity))
        responses.append(dict(proof=sha256(before.tobytes()).hexdigest(),index=truth,
                              correct=int(selected)==truth,entry=distance(before,reference),
                              start=distance(before,start),to_goal=distance(after,examples[wanted]),
                              to_other=distance(after,examples[-wanted])))
        observe(wheel(*choice,-command[3]))
    d.natural(1)
    delta = distance(examples[-1],examples[1])
    return dict(setup=max(errors),spread=delta,probes=responses,
                matched=responses[0]["proof"]==responses[1]["proof"])


def transfer(mode,seed,groups,combined=False,dialogue=False):
    from surface_x import Display
    if not 1<=groups<=80 or mode not in ("mousepad","thunar"):
        raise ValueError("bounded lab only")
    d = Display()
    rows = []
    for group in range(groups):
        key = seed+113*group
        with examples(d,["mousepad","thunar"],key) as ids:
            rows.append(branch(d,mode,ids,group,Random(key),combined,seed if dialogue else None))
    # Grade only after the last selection, outside the worker's input stream.
    (OUT/"answers.json").write_text(json.dumps(dict(rows=rows,seed=seed,source=mode)))
    visible("done")


if __name__=="__main__":
    guard()
    if sys.argv[1] in ("train","dev"):
        collect(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1] in ("transfer","combined","dialogue"):
        transfer(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[1]!="transfer",
                 sys.argv[1]=="dialogue")
    else:
        for item in sys.argv[1:]:
            check(item)
