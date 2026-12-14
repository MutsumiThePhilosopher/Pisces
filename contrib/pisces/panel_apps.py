"""Two disposable minimized GTK clients for a real Xfce window list."""
import os
import socket
import sys

import gi
gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk


def run():
    if ({name for _, name in socket.if_nameindex()} != {"lo"}
            or not os.environ["XAUTHORITY"].startswith(os.environ["HOME"]+"/")
            or os.environ["PISCES_TEST_DISPLAY"] != "disposable"):
        raise RuntimeError("private test display required")
    clients = []
    for title, icon in zip(sys.argv[1:], ("mail-unread", "x-office-calendar"), strict=True):
        client = Gtk.Window(title=title)
        client.set_icon_name(icon)
        client.set_default_size(420, 370)
        client.add(Gtk.Label(label=title))
        client.show_all()
        client.iconify()
        clients.append(client)

    def request(stream, state):
        raw = stream.readline()
        if not raw:
            Gtk.main_quit()
            return False
        channel, urgent = map(int, raw.split())
        clients[channel].set_urgency_hint(bool(urgent))
        print("applied", flush=True)
        return True

    GLib.io_add_watch(sys.stdin, GLib.PRIORITY_DEFAULT, GLib.IO_IN | GLib.IO_HUP, request)
    GLib.timeout_add(900, lambda: print("ready", flush=True))
    Gtk.main()


if __name__ == "__main__":
    run()
