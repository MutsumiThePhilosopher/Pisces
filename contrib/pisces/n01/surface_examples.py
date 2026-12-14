"""Disposable pages drawn by native toolkits. No markers, interface or metadata for the agent."""
from pathlib import Path
from random import Random
import sys

from surface_lab import guard


ITEMS = ("cedar silver orchid river pearl winter orange hill cloud stone field white town "
         "bridge maple road old new port pond woods west east north south street lake city").split()


def page(seed):
    rng = Random(seed)
    rows = []
    for i in range(160):
        row = " ".join(rng.choices(ITEMS,k=rng.randint(1,10))).title()
        rows.append(f"{i+1:3d}   {row}    {rng.randrange(10,99)}")
    return rows


def gtk(seed,kind):
    import gi
    gi.require_version("Gtk","3.0")
    from gi.repository import Gtk
    rng = Random(seed+101)
    Gtk.Settings.get_default().set_property("gtk-enable-animations",False)
    Gtk.Settings.get_default().set_property("gtk-cursor-blink",False)
    stylesheet = Gtk.CssProvider()
    css = "* {font-size: %dpx;}" % rng.choice([13,15,17,20,22])
    stylesheet.load_from_data(css.encode())
    window = Gtk.Window()
    window.get_style_context().add_provider_for_screen(window.get_screen(),stylesheet,600)
    window.set_default_size(500,400)
    window.connect("destroy",Gtk.main_quit)
    outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    window.add(outer)
    if rng.random()<.6:
        bar = Gtk.HeaderBar()
        bar.props.title = rng.choice(ITEMS).title()
        outer.pack_start(bar,False,False,0)
    scroll = Gtk.ScrolledWindow()
    outer.pack_start(scroll,True,True,0)
    if kind=="text":
        view = Gtk.TextView()
        view.set_editable(False)
        view.set_cursor_visible(False)
        view.set_wrap_mode(rng.choice([Gtk.WrapMode.WORD,Gtk.WrapMode.NONE]))
        view.get_buffer().set_text("\n".join(page(seed)))
    elif kind=="table":
        table = Gtk.ListStore(str,str,str)
        for line in page(seed):
            table.append((line[:3],line[6:-6],line[-2:]))
        view = Gtk.TreeView(model=table)
        view.set_enable_search(False)
        for n,key in enumerate(["No.","Location","Size"]):
            view.append_column(Gtk.TreeViewColumn(key,Gtk.CellRendererText(),text=n))
    else:
        raise ValueError("example not present")
    scroll.add(view)
    window.show_all()
    Gtk.main()


def qt(seed,kind):
    from PyQt5 import QtWidgets as Q
    from PyQt5.QtCore import Qt
    app = Q.QApplication([])
    rng = Random(seed+9)
    window = Q.QWidget()
    window.resize(440,450)
    window.setStyleSheet("* { font-size: %dpx; }"%rng.choice([12,15,17,21]))
    layout = Q.QVBoxLayout(window)
    if rng.random()<.5:
        layout.addWidget(Q.QLabel(rng.choice(ITEMS).title()+" "+rng.choice(ITEMS).title()))
    if kind=="list":
        pane = Q.QListWidget()
        pane.addItems(page(seed))
        pane.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    elif kind=="plain":
        pane = Q.QTextEdit()
        pane.setReadOnly(True)
        pane.setText("\n".join(page(seed)))
    elif kind=="cells":
        pane = Q.QTableWidget(160,3)
        pane.setHorizontalHeaderLabels(["Name","Details","Estimate"])
        for i,row in enumerate(page(seed)):
            for j,s in enumerate((row[6:15],row[15:-6],row[-2:])):
                pane.setItem(i,j,Q.QTableWidgetItem(s))
    else:
        raise ValueError("example not present")
    layout.addWidget(pane)
    window.show()
    app.exec_()


if __name__=="__main__":
    guard()
    kind,seed = sys.argv[1:]
    (gtk if kind in ("text","table") else qt)(int(seed),kind)
