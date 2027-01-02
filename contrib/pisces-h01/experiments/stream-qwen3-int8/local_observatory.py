"""Run a local Stream-Qwen3 session with three active model columns."""

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
from threading import Condition, Thread
import time
import traceback

from runtime import AutoTokenizer, Stream, load_model

try:
    import psutil
except ImportError:
    psutil = None


ASSETS = Path(__file__).with_name("observatory")
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / ".pisces" / "stream-qwen3-8b" / "int8"
TRACKS = ((0, "User"), (2, "Analytical"), (1, "Output"))
DISPLAY_ROWS = 80


class LocalRun:
    def __init__(self, model_path, window, interval):
        self.model_path = model_path
        self.window = window
        self.interval = interval
        self.changed = Condition()
        self.stream = None
        self.running = True
        self.failure = None
        self.session = 1
        self.rows = deque(maxlen=DISPLAY_ROWS)
        self.durations = deque(maxlen=16)
        self.process = psutil.Process() if psutil else None
        self.frame = self.snapshot()

    def snapshot(self):
        tracks = []
        for index, name in TRACKS:
            tokens = [row[index] for row in self.rows]
            activity = "".join("0" if token == self.stream.silence else "1" for token in tokens)
            spoken = [token for token, visible in zip(tokens, activity) if visible == "1"]
            text = self.stream.tokenizer.decode(spoken, skip_special_tokens=True) if spoken else ""
            tracks.append({"name": name, "text": text, "activity": activity})
        return {
            "session": self.session,
            "row": self.stream.cursor if self.stream else 0,
            "cached_rows": min(self.stream.cache.seen // 3, self.window) if self.stream else 0,
            "window": self.window,
            "columns": 3,
            "rate": round(len(self.durations) / sum(self.durations), 2) if self.durations else None,
            "tracks": tracks,
        }

    def state(self):
        with self.changed:
            phase = ("error" if self.failure else "loading" if self.stream is None
                     else "running" if self.running else "paused")
            return {
                **self.frame, "phase": phase, "error": self.failure,
                "queued": len(self.stream.queue) if self.stream else 0,
                "memory_gib": round(self.process.memory_info().rss / 1024**3, 2) if self.process else None,
            }

    def run(self):
        try:
            sys.path.insert(0, str(self.model_path))
            model = load_model(self.model_path)
            tokenizer = AutoTokenizer.from_pretrained(self.model_path / "upstream", local_files_only=True)
            with self.changed:
                self.stream = Stream(model, tokenizer, self.window, temperature=0.6, channels=3)
            print("Three-channel model ready", flush=True)
            while True:
                with self.changed:
                    self.changed.wait_for(lambda: self.running)
                    started = time.monotonic()
                    self.rows.append(self.stream.step())
                    if self.stream.cursor > 1:
                        self.durations.append(time.monotonic() - started)
                    self.frame = self.snapshot()
                    self.changed.wait(timeout=self.interval)
        except Exception as exc:
            traceback.print_exc()
            with self.changed:
                self.failure = str(exc) or type(exc).__name__
                self.running = False

    def require_model(self):
        if self.failure or self.stream is None:
            raise RuntimeError("模型暂未就绪。")

    def submit(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 2048:
            raise ValueError("请输入 1 到 2048 字符的内容。")
        with self.changed:
            self.require_model()
            try:
                self.stream.submit(text)
            except ValueError as exc:
                raise ValueError("当前输入超过上下文可容纳的长度，请缩短后重试。") from exc
            self.running = True
            self.changed.notify()

    def control(self, action):
        if action not in ("pause", "resume", "reset"):
            raise ValueError("未知的会话操作。")
        with self.changed:
            self.require_model()
            if action == "reset":
                self.stream = Stream(self.stream.model, self.stream.tokenizer, self.window,
                                     temperature=0.6, channels=3)
                self.rows.clear()
                self.durations.clear()
                self.session += 1
                self.frame = self.snapshot()
            else:
                self.running = action == "resume"
            self.changed.notify()


def serve(run, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *_):
            pass

        def allowed(self):
            port = self.server.server_port
            addresses = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origins = {"http://" + address for address in addresses}
            origin = self.headers.get_all("Origin", [])
            hosts = self.headers.get_all("Host", [])
            return (len(hosts) == 1 and hosts[0] in addresses and
                    (not origin or len(origin) == 1 and origin[0] in origins))

        def respond(self, status, data, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, data):
            self.respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            if not self.allowed():
                return self.send_json(403, {"error": "仅限本机观测站。"})
            if self.path == "/api/state":
                return self.send_json(200, run.state())
            asset = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                     "/app.js": ("app.js", "text/javascript")}.get(self.path)
            if asset is None:
                return self.send_json(404, {"error": "页面不存在。"})
            name, mime = asset
            self.respond(200, (ASSETS / name).read_bytes(), mime)

        def do_POST(self):
            if not self.allowed() or self.headers.get("Transfer-Encoding"):
                return self.send_json(403, {"error": "仅限本机观测站。"})
            if self.path not in ("/api/input", "/api/control"):
                return self.send_json(404, {"error": "接口不存在。"})
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if (len(lengths) != 1 or not 1 <= int(lengths[0]) <= 16384 or
                        self.headers.get("Content-Type") != "application/json"):
                    raise ValueError("请求格式有误。")
                data = json.loads(self.rfile.read(int(lengths[0])))
                if not isinstance(data, dict):
                    raise ValueError("请求格式有误。")
                if self.path == "/api/input":
                    run.submit(data.get("text"))
                else:
                    run.control(data.get("action"))
            except (ValueError, UnicodeError) as exc:
                return self.send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                return self.send_json(503, {"error": str(exc)})
            self.send_json(200, run.state())

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Observatory ready http://127.0.0.1:{server.server_port}/", flush=True)
        Thread(target=run.run, daemon=True, name="three-stream-model").start()
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local three-channel Stream-Qwen3 observatory.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--window", type=int, default=256)
    parser.add_argument("--interval", type=float, default=0.6, help="Idle time after each generated row.")
    args = parser.parse_args()
    if not 16 <= args.window <= 512 or not math.isfinite(args.interval) or args.interval < 0:
        parser.error("Require a window of 16–512 rows and a finite, nonnegative interval.")
    serve(LocalRun(args.model.resolve(), args.window, args.interval), args.port)
