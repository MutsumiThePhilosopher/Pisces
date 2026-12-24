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
        try:
            page.goto(args.url,wait_until="domcontentloaded",timeout=12000)
        except Error as exc:
            # Keep the app alive on ordinary URL/DNS failure; no implicit retry.
            status="navigation failed: "+clean(str(exc).splitlines()[0])[:120]
        navmode=False; address=""
        try:
            while True:
                try:
                    tree=page.locator("body").aria_snapshot(timeout=1000)
                    focus=page.evaluate("""() => {
                      const e = document.activeElement;
                      return e && e !== document.body ?
                        [e.tagName, e.getAttribute('aria-label') || e.innerText ||
                         e.getAttribute('placeholder') || e.name || ''].join(' ') : 'page';
                    }""")
                    rows,cols=stdscr.getmaxyx()
                    lines=[]
                    for line in tree.splitlines():
                        lines += textwrap.wrap(clean(line),max(20,cols-1),replace_whitespace=False) or [""]
                    end=max(0,len(lines)-max(1,rows-4))
                    top=min(top,end)
                    frame=[f"WEB: {page.title()} | {page.url}", f"FOCUS: {clean(focus)}"]+lines[top:top+rows-4]
                    while len(frame)<rows-2: frame.append("")
                    frame += [("URL: "+address) if navmode else f"VIEW {top+1}/{max(1,len(lines))} {status}",
                              "Tab/Enter/type | PgUp/PgDn | Ctrl+L URL | Ctrl+B Back | F8 image | Ctrl+Q quit"]
                    if frame!=last:
                        stdscr.erase()
                        for idx,line in enumerate(frame[:rows]):
                            try: stdscr.addnstr(idx,0,clean(line),cols-1)
                            except curses.error: pass
                        stdscr.refresh()
                        last=frame
                except Error:
                    status="page temporarily unavailable"
                try: ch=stdscr.get_wch()
                except curses.error: continue
                try:
                    if ch=="\x11": break # ctrl-q
                    if navmode:
                        if ch in ("\r","\n",curses.KEY_ENTER):
                            target=urljoin(page.url,address)
                            if allowed(target):
                                page.goto(target,wait_until="domcontentloaded",timeout=6000)
                                top=0; status="navigated"
                            else: status="origin denied"
                            navmode=False
                        elif ch=="\x1b": navmode=False
                        elif ch in (curses.KEY_BACKSPACE,"\x7f","\b"): address=address[:-1]
                        elif isinstance(ch,str) and ch.isprintable() and len(address)<1024: address+=ch
                        continue
                    if ch=="\x0c": navmode=True; address=""; continue # ctrl+l
                    if ch=="\x02": page.go_back(wait_until="domcontentloaded",timeout=6000); top=0; continue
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
