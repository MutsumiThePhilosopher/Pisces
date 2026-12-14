"""Generated typing and reading pauses inside a blank, offline GTK 3 session."""
import os
import random
import socket
import sys

import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, GLib


EN = ("Check whether the meeting room is available on Friday.",
      "Update the slides with last week's numbers.",
      "Get coffee before the call.",
      "Move the files to the shared folder after review.",
      "Bring the notebook and the charger.",
      "Which of the two drawings works better on the first page?",
      "Look up the opening hours for the library.",
      "Double check the route before leaving.")
ZH = ("明天把这周整理的材料发给大家。",
      "记得在出门前看一下天气预报。",
      "把两张图换个位置，看看标题会不会更清楚。",
      "下周五的会议室还需要确认。",
      "图书馆周末几点开门？",
      "下班路上买点水果和面包。",
      "演示之前再检查一遍数字和日期。",
      "带上电脑和充电器。")


def main(seed, language):
    if ({name for _, name in socket.if_nameindex()} != {"lo"}
            or not os.environ["XAUTHORITY"].startswith(os.environ["HOME"]+"/")):
        raise RuntimeError("requires the private test session")
    rng = random.Random(seed)
    lines = ZH if language == "zh" else EN
    window = Gtk.Window()
    window.set_default_size(522, 370)
    window.move(20, 80)
    scroll = Gtk.ScrolledWindow()
    scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
    area = Gtk.TextView()
    area.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
    area.set_left_margin(15)
    area.set_right_margin(15)
    area.set_top_margin(10)
    area.set_pixels_below_lines(4)
    buf = area.get_buffer()
    scroll.add(area)
    window.add(scroll)
    window.show_all()
    area.grab_focus()

    def entries():
        while True:
            for item in rng.sample(lines, len(lines)):
                for c in item:
                    yield c, rng.randint(75, 270) if language == "en" else rng.randint(160, 430)
                yield "\n", rng.randint(450, 3500)

    stream = entries()

    def write():
        character, pause = next(stream)
        buf.insert_at_cursor(character)
        area.scroll_mark_onscreen(buf.get_insert())
        GLib.timeout_add(pause, write)
        return False

    GLib.timeout_add(500, write)
    Gtk.main()


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
