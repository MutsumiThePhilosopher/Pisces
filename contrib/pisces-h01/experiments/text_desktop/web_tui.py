"""P0.1 trusted fixture Chromium text browser. No external browsing or model calls.
Render app accessibility semantics, forward actual keyboard input to Chromium.
This program is a terminal application, launched unchanged by Desktop's PTY.
"""
import argparse, curses, time, textwrap
from pathlib import Path
from urllib.parse import urlsplit, urljoin
from playwright.sync_api import sync_playwright, Error

def clean(s):
    return "".join(ch if ch.isprintable() else " " for ch in str(s))

def main(stdscr, args):
    origin=urlsplit(args.url)
    if args.public_readonly:
        if origin.scheme!="https" or origin.hostname!="www.iana.org" or origin.port is not None or origin.username:
            raise ValueError("public_study_origin_only")
    elif origin.scheme!="http" or origin.hostname!="127.0.0.1" or not origin.port:
        raise ValueError("trusted_loopback_fixture_only")
    def allowed(url):
        u=urlsplit(url)
        return (u.scheme,u.hostname,u.port)==(origin.scheme,origin.hostname,origin.port) and not u.username
    curses.curs_set(0)
    stdscr.keypad(True)
    stdscr.timeout(120)
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=args.chromium,headless=True,chromium_sandbox=True,timeout=10000)
        ctx=b.new_context(viewport={"width":900,"height":700},accept_downloads=False,service_workers="block")
        # Trusted local fixture only, no real accounts. Navigation and all
        # subresources to other origins denied. Browser sandbox stays enabled.
        ctx.route("**/*", lambda r: r.continue_() if allowed(r.request.url) and (not args.public_readonly or r.request.method in ("GET","HEAD")) else r.abort())
        page=ctx.new_page()
        top=0; status="ready"; last=None
        navigation_failed=False
        last_address=args.url

        def committed(frame):
            nonlocal navigation_failed, last_address, top
            if frame == page.main_frame:
                navigation_failed=not allowed(frame.url)
                if not navigation_failed:
                    last_address=frame.url
                top=0

        def request_failed(request):
            nonlocal navigation_failed
            if (request.is_navigation_request() and request.failure!="net::ERR_ABORTED"
                    and request.frame == page.main_frame):
                navigation_failed=True

        page.on("framenavigated", committed)
        page.on("requestfailed", request_failed)
        try:
            page.goto(args.url,wait_until="domcontentloaded",timeout=12000)
        except Error:
            # Keep the app alive on ordinary URL/DNS failure; no implicit retry.
            navigation_failed=True
        navmode=False; address=""
        try:
            while True:
                rows,cols=stdscr.getmaxyx()
                frame=["WEB: PAGE UNAVAILABLE", "FOCUS: unknown"]
                footer="Observation unavailable. Use Ctrl+L to navigate or Ctrl+B to go back."
                if not navigation_failed:
                    try:
                        tree=page.locator("body").aria_snapshot(timeout=1000)
                        focus=page.evaluate("""() => {
                          const e = document.activeElement;
                          return e && e !== document.body ?
                            [e.tagName, e.getAttribute('aria-label') || e.innerText ||
                             e.getAttribute('placeholder') || e.name || ''].join(' ') : 'page';
                        }""")
                        title=page.title()
                        lines=[]
                        for line in tree.splitlines():
                            lines += textwrap.wrap(clean(line),max(20,cols-1),replace_whitespace=False) or [""]
                        top=min(top,max(0,len(lines)-max(1,rows-4)))
                        if not navigation_failed:
                            frame=[f"WEB: {title} | {page.url}", f"FOCUS: {clean(focus)}"]+lines[top:top+rows-4]
                            footer=f"VIEW {top+1}/{max(1,len(lines))} {status}"
                    except Error:
                        # Render the missing view below instead of retaining the old screen.
                        pass
                while len(frame)<rows-2: frame.append("")
                frame += [("URL: "+address) if navmode else footer,
                          "Tab/Enter/type | PgUp/PgDn | Ctrl+L URL | Ctrl+B Back | F8 image | Ctrl+Q quit"]
                if frame!=last:
                    stdscr.erase()
                    for idx,line in enumerate(frame[:rows]):
                        try: stdscr.addnstr(idx,0,clean(line),cols-1)
                        except curses.error: pass
                    stdscr.refresh()
                    last=frame
                try: ch=stdscr.get_wch()
                except curses.error: continue
                try:
                    if ch=="\x11": break # ctrl-q
                    if navmode:
                        if ch in ("\r","\n",curses.KEY_ENTER):
                            target=urljoin(last_address,address)
                            navmode=False
                            if allowed(target):
                                try:
                                    page.goto(target,wait_until="domcontentloaded",timeout=6000)
                                    status="navigated"
                                except Error:
                                    navigation_failed=True
                            else: status="origin denied"
                        elif ch=="\x1b": navmode=False
                        elif ch in (curses.KEY_BACKSPACE,"\x7f","\b"): address=address[:-1]
                        elif isinstance(ch,str) and ch.isprintable() and len(address)<1024: address+=ch
                        continue
                    if ch=="\x0c": navmode=True; address=""; continue # ctrl+l
                    if ch=="\x02":
                        try:
                            page.go_back(wait_until="domcontentloaded",timeout=6000)
                        except Error:
                            navigation_failed=True
                        continue
                    if navigation_failed:
                        continue
                    if ch==curses.KEY_F8:
                        # Local evidence only. No model access or network.
                        page.screenshot(path=args.screenshot,timeout=3000)
                        status="image captured"; continue
                    if ch==curses.KEY_NPAGE: top+=max(1,rows-4); continue
                    if ch==curses.KEY_PPAGE: top=max(0,top-max(1,rows-4)); continue
                    mapping={"\t":"Tab","\r":"Enter","\n":"Enter",curses.KEY_ENTER:"Enter",
                             curses.KEY_LEFT:"ArrowLeft",curses.KEY_RIGHT:"ArrowRight",
                             curses.KEY_UP:"ArrowUp",curses.KEY_DOWN:"ArrowDown",
                             curses.KEY_BTAB:"Shift+Tab",curses.KEY_BACKSPACE:"Backspace",
                             "\x7f":"Backspace","\x1b":"Escape"}
                    if ch in mapping: page.keyboard.press(mapping[ch])
                    elif isinstance(ch,str) and ch.isprintable(): page.keyboard.type(ch)
                except Error as exc:
                    status=type(exc).__name__
        finally:
            ctx.close();b.close()
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--public-readonly",action="store_true"); parser.add_argument("--url",required=True); parser.add_argument("--chromium",required=True);parser.add_argument("--screenshot",required=True)
    args=parser.parse_args()
    curses.wrapper(main,args)
