"""Synthetic service windows in the isolated lab only, behind the real mouse boundary."""
import sys
from contextlib import closing

from n01.registration import Register,rows
from surface_evidence import Viewer,emit,guard


class Service(Register):
    def description(self,index):
        return self.view.offered[index]

    def visit(self,index):
        return self.attempt(index)

    def phases(self):
        yield "apply",list(range(len(self.view.offered)))

    def confirmed(self):
        (actual,) = self.db.execute("SELECT a,b FROM entries")
        if tuple(actual)!=self.view.first:
            raise ValueError("missing initial deposit")
        return actual


def present(window,view,column):
    with closing(Service(view,column)) as app:
        top = app.confirmed()
        emit("visible",view.title,view.fields,top)
        window.interact(app,view.title+"    已有 "+"  ".join(k+"="+v for k,v in zip(view.fields,top)))
        if app.attempts!=1 or app.confirmed()!=top:
            raise ValueError("missing or unreversed operation")


def run(seed,count):
    guard()
    window = Viewer()
    for case in rows("later",seed,count,reorder=True):
        present(window,case.past,case.column)
        if sys.stdin.readline(12)!="sealed\n":
            raise ValueError("no write acknowledgement")
        present(window,case.current,case.column)
    window.window.destroy()
    emit("complete",count*4)


if __name__=="__main__":
    run(int(sys.argv[1]),int(sys.argv[2]))
