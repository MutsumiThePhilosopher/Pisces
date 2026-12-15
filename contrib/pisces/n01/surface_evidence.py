"""Test-only, air-gapped window over generated files and transactions.

There is no model, proof checker or identity mapping here. Only requested
indices can be executed. File names, modes, and SQL live in the disposable
test equipment. The learner receives the displayed columns, pixels and the
result of the requested operation, never the access rules or the loan table.
"""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
import tkinter as tk

from surface_lab import guard
from surface_x import Display


def emit(*args):
    print(json.dumps(args,ensure_ascii=False,separators=(",",":")),flush=True)


class Files:
    def __init__(self,root):
        self.root = root
        self.ids = {}
        self.index = {}
        self.first = root/"青石"
        self.write(self.first,b"notes about a small test")

    def write(self,path,raw):
        path.write_bytes(raw)
        self.index[path.stat().st_ino] = sha256(raw).hexdigest()[:6]

    def description(self,p):
        m = p.stat()
        return (p.name,self.index[m.st_ino],str(self.ids.setdefault(m.st_ino,len(self.ids)+173)),str(m.st_size))

    def visit(self,p):
        try:
            return sha256(p.read_bytes()).hexdigest()[:6]==self.index[p.stat().st_ino]
        except PermissionError:
            return False

    def phases(self):
        yield "first",[self.first]
        self.first = self.first.rename(self.root/"麦田")
        yield "renamed",[self.first]
        second = self.root/"青石"
        self.write(second,self.first.read_bytes())
        second.chmod(0)
        yield "copy",[second,self.first]
        yield "correction",[second,self.first]
        self.write(self.first,b"independent edit of the original entry")
        second = second.rename(self.root/"白果")
        yield "changed",[second,self.first]
        yield "independent",[second]


class Library:
    def __init__(self,root):
        self.db = sqlite3.connect(root/"circulation.sqlite")
        self.db.executescript("""
        CREATE TABLE stock (code TEXT PRIMARY KEY, work TEXT, title TEXT, label TEXT);
        CREATE TABLE loans (code TEXT PRIMARY KEY REFERENCES stock(code), holder TEXT);
        INSERT INTO stock VALUES ('25421','W17','Across','4A'),('45214','W17','Across','4B'),
                                 ('48312','W86','Wood','8C');
        INSERT INTO loans VALUES ('25421','R');
        """)
        self.db.commit()

    def description(self,p):
        return self.db.execute("select work,title,code,label from stock where code=?",(p,)).fetchone()

    def visit(self,p):
        self.db.execute("savepoint check_loan")
        try:
            self.db.execute("insert into loans values (?,?)",(p,"S"))
            return True
        except sqlite3.IntegrityError:
            return False
        finally:
            # Every check exercises the actual uniqueness constraint but
            # never issues a loan or mutates the next decision's state.
            self.db.execute("rollback to check_loan")
            self.db.execute("release check_loan")

    def phases(self):
        yield "available",["45214"]
        yield "borrowed",["25421"]
        self.db.execute("update stock set label=case label when '4A' then '4B' else '4A' end where work='W17'")
        self.db.commit()
        yield "relocate",["45214"]
        yield "relabelled",["25421","45214"]


class Viewer:
    def __init__(self):
        self.display = Display()
        self.window = tk.Tk()
        self.window.overrideredirect(True)
        self.window.geometry("800x500+0+0")
        self.window.configure(bg="#eaeff3")
        self.title = tk.Label(self.window,font=("Sans",23),bg="#eaeff3")
        self.title.place(x=40,y=40)
        self.label = tk.Label(self.window,text="",font=("Sans",18))
        self.label.place(x=40,y=352,width=720,height=80)
        self.buttons = []
        for i in range(4):
            widget = tk.Button(self.window,command=lambda i=i:self.click(i),font=("Sans",15))
            self.buttons.append(widget)
        self.actions = []

    def click(self,i):
        if self.actions or not 0<=i<len(self.items):
            raise RuntimeError("unexpected contact")
        ok = self.task.visit(self.items[i])
        self.label.configure(text="Available" if ok else "Unavailable",
                             bg="#a0d2b0" if ok else "#f2c6a4")
        self.actions.append((i,ok))

    def frame(self):
        self.window.update()
        return b64encode(self.display.see().tobytes()).decode()

    def interact(self,task,tag):
        self.task = task
        self.title.configure(text=tag)
        for stage,items in task.phases():
            self.actions = []
            self.items = items
            self.label.configure(text="Select an entry",bg="#f7f8fa")
            for button in self.buttons:
                button.place_forget()
            positions = []
            rows = [task.description(k) for k in items]
            for i,row in enumerate(rows):
                y = 136+96*i if len(rows)<=2 else 87+62*i
                height = 66 if len(rows)<=2 else 53
                self.buttons[i].configure(text="     ".join(row))
                self.buttons[i].place(x=40,y=y,width=720,height=height)
                positions.append([.5,(y+height//2)/500,0,0,1,0,0])
            emit("screen",stage,self.frame(),rows,positions)
            line = sys.stdin.readline(12)
            which = int(line)
            if which==-1:
                emit("abstained")
                continue
            if not 0<=which<len(items):
                raise ValueError("no such contact")
            before = time.monotonic()
            self.display.perform(positions[which])
            self.window.update()
            if len(self.actions)!=1 or self.actions[0][0]!=which:
                raise ValueError("physical outcome uncertain")
            emit("observed",self.frame(),time.monotonic()-before,which,self.actions[0][1])


if __name__=="__main__":
    guard()
    office = Viewer()
    with TemporaryDirectory() as folder:
        office.interact(Files(Path(folder)),"Read file")
        library = Library(Path(folder))
        try:
            office.interact(library,"Check loan request")
        finally:
            library.db.close()
    office.window.destroy()
    emit("complete")
