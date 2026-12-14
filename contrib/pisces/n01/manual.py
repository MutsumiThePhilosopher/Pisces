"""Look up selected public API names in the upstream Python 3.12 manual.

No prompts, examples or model-generated data are sent. Only public fixed
paths are eligible. Downloaded text is data, never commands.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import urllib.request
import zlib


ROOT = "https://docs.python.org/3.12/"
ALLOW = {"objects.inv","library/pathlib.html","library/glob.html","library/fnmatch.html"}
APIS = {"pathlib.Path.glob","pathlib.PurePath.match","glob.glob","fnmatch.fnmatchcase"}
LIMIT = 2_000_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None


def fetch(relative):
    if relative not in ALLOW:
        raise ValueError("outside approved manuals")
    url = ROOT+relative
    opener = urllib.request.build_opener(Direct)
    with opener.open(url,timeout=20) as response:
        data = response.read(LIMIT+1)
        if not 0<len(data)<=LIMIT or response.url!=url or response.status!=200:
            raise ValueError("unexpected response")
    return data


def names(index):
    first = index.split(b"\n",4)
    if (len(first)!=5 or first[0]!=b"# Sphinx inventory version 2"
            or b"Python" not in first[1] or b"zlib" not in first[3]):
        raise ValueError("not an upstream index")
    decoder = zlib.decompressobj()
    text = decoder.decompress(first[4],8_000_000)
    if not decoder.eof:
        raise ValueError("incomplete or oversized index")
    result = {}
    for line in text.decode().splitlines():
        key,kind,_,url,_ = line.split(" ",4)
        if key in APIS and kind in ("py:method","py:function"):
            path,_,anchor = url.partition("#")
            if path in ALLOW and path.endswith(".html") and anchor in ("$",key):
                result[key] = path
    return result


class Definition(HTMLParser):
    """Extract the definition under a selected Sphinx signature."""
    def __init__(self,key):
        super().__init__()
        self.key = key
        self.armed = False
        self.finished = False
        self.depth = 0
        self.parts = []

    def handle_starttag(self,tag,attrs):
        if self.finished:
            return
        if tag=="dt" and dict(attrs).get("id")==self.key:
            self.armed = True
        if self.armed and tag=="dd":
            self.depth += 1
        if self.depth and tag in ("p","pre","li"):
            self.parts.append(" ")

    def handle_endtag(self,tag):
        if tag=="dd" and self.depth:
            self.depth -= 1
            if not self.depth:
                self.finished = True
        if self.depth and tag in ("p","pre","li"):
            self.parts.append(" ")

    def handle_data(self,data):
        if self.depth:
            self.parts.append(data)

    def excerpt(self):
        text = " ".join("".join(self.parts).split())
        if not self.finished or len(text)<40:
            raise ValueError("definition missing")
        return text[:1800]


def read(keys,root,online):
    if not keys or not set(keys)<=APIS:
        raise ValueError("expected public library symbols")
    if online:
        root.mkdir(mode=0o700,parents=False,exist_ok=True)
    cache = {}
    def enter(rel):
        if rel not in ALLOW:
            raise ValueError("untrusted link")
        out = root/rel.split("/")[-1]
        if rel not in cache:
            if online and not out.exists():
                data = fetch(rel)
                with out.open("xb") as f:
                    f.write(data)
            if out.is_symlink() or not out.is_file() or out.stat().st_size>LIMIT:
                raise ValueError("invalid source")
            cache[rel] = out.read_bytes()
        return cache[rel]
    index = names(enter("objects.inv"))
    items = {}
    for symbol in sorted(set(keys)):
        path = index[symbol]
        parser = Definition(symbol)
        parser.feed(enter(path).decode())
        parser.close()
        excerpt = parser.excerpt()
        items[symbol] = dict(url=ROOT+path+"#"+symbol,characters=len(excerpt),excerpt=excerpt)
    return dict(sources={k:digest(v) for k,v in cache.items()},items=items)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("questions",type=Path)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--online",action="store_true")
    args = cli.parse_args()
    questions = args.questions.read_bytes()
    symbols = {item[1] for q in json.loads(questions) for item in q["public"]}
    data = read(symbols,args.cache,args.online)
    print(json.dumps(dict(observed=datetime.now(timezone.utc).isoformat(),online=args.online,
                          questions=digest(questions),**data),indent=2))
