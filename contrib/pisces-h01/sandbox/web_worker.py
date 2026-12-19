"""One anonymous public read in an operator-spawned, empty filesystem namespace."""
from __future__ import annotations

from http.client import HTTPException, HTTPSConnection
import os
from pathlib import Path
import signal
import socket
import ssl
import sys
from urllib.parse import urlsplit, quote_plus, urljoin

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pisces_h01.codec import Rejected, canonical, parse, require
from pisces_h01.public_read import address, failure, public_ip, validate
from pisces_h01.web_content import extract

MAX_BYTES = 512*1024


def destination(host):
    # Absolute DNS name: never consult a private DNS search suffix.
    records = socket.getaddrinfo(host+".", 443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    ips = []
    for af, _, _, _, endpoint in records:
        require(af in (socket.AF_INET, socket.AF_INET6) and endpoint[1] == 443, "dns")
        ip = public_ip(endpoint[0])
        if af == socket.AF_INET:
            ips.append(ip)
    if not ips:
        raise OSError
    return ips[0]


class Pinned(HTTPSConnection):
    def connect(self):
        require(self.port == 443 and not self._tunnel_host, "public_https")
        target = destination(self.host)
        bare = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            bare.settimeout(3.7)
            bare.connect((target, 443))
            require(bare.getpeername() == (target, 443), "wrong_peer")
            self.sock = self._context.wrap_socket(bare, server_hostname=self.host)
        finally:
            bare.close()


def fetch(obj):
    validate(obj)
    search = obj["op"] == "search"
    url = address("https://cn.bing.com/search?q="+quote_plus(obj["query"]) if search else obj["url"])
    seen = set()
    for _ in range(3):
        require(url not in seen, "redirect_loop")
        seen.add(url)
        parts = urlsplit(url)
        context = ssl.create_default_context(cafile="/etc/ssl/certs/ca-certificates.crt")
        with_link = Pinned(parts.hostname, timeout=3.7, context=context)
        try:
            path = parts.path + ("?"+parts.query if parts.query else "")
            with_link.request("GET", path, headers={"User-Agent": "Mozilla/5.0 (compatible; PiscesReader/1.0)",
                              "Accept": "text/html, text/plain, application/json, application/xhtml+xml",
                              "Accept-Encoding": "identity", "Connection": "close"})
            with with_link.getresponse() as reply:
                if reply.status in (301,302,303,307,308):
                    values = reply.headers.get_all("Location", [])
                    require(len(values) == 1 and values[0].isprintable() and len(values[0]) <= 512,
                            "redirect")
                    url = address(urljoin(url, values[0]).split("#",1)[0])
                    if search:
                        require(urlsplit(url).hostname in ("cn.bing.com","www.bing.com"), "search_host")
                    continue
                if reply.status != 200:
                    return failure("http_error")
                if (reply.getheader("Content-Encoding", "identity").lower() != "identity" or
                        reply.getheader("Content-Disposition", "").lower().startswith("attachment")):
                    return failure("unsupported")
                mime = reply.headers.get_content_type()
                charset = reply.headers.get_content_charset("utf-8")
                data = reply.read(MAX_BYTES+1)
                return extract(url, mime, charset, data[:MAX_BYTES], search=search, page=obj.get("page", 1),
                               truncated=len(data)>MAX_BYTES)
        finally:
            with_link.close()
    return failure("unreachable")


def main():
    require(os.geteuid() != 0 and socket.gethostname() == "public-read" and
            not Path("/proc").exists() and not Path("/home").exists(), "read_sandbox")
    signal.alarm(6)
    try:
        answer = fetch(parse(sys.stdin.buffer.read(2049), 2048))
    except (Rejected, ValueError, UnicodeError):
        answer = failure("denied")
    except TimeoutError:
        answer = failure("timeout")
    except (OSError, HTTPException):
        answer = failure("unreachable")
    except Exception:
        answer = failure("unsupported")
    print(canonical(answer), flush=True)


if __name__ == "__main__":
    main()
