"""Local single-listener playback server. Only these three static files are exposed."""
import argparse
import json
import queue
import re
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

from jam import ROOT, SAMPLE_RATE, load_pipeline, stream
from directions import Directions

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/player.js": ("player.js", "text/javascript; charset=utf-8"),
}


class Performance:
    def __init__(self, request):
        self.options = request
        self.id = secrets.token_hex(16)
        self.stop = threading.Event()
        self.audio = queue.Queue(maxsize=2)
        self.directions = Directions(request["bpm"], request["key"])
        self.last = time.monotonic()
        self.session = None
        self.error = None
        self.gain = None
        self.published = 0

    def steer(self, text, position):
        cue = self.directions.add(text)
        active = self.session
        if active and isinstance(position, (float, int)) and 0 <= position <= self.published / SAMPLE_RATE:
            active.try_steer(self.published / SAMPLE_RATE - position)
        return cue

    def cancel(self):
        self.stop.set()
        active = self.session
        if active:
            active.request_cancel()

    def publish(self, chapter, pcm):
        # Keep a constant gain across packets so a quiet passage stays quiet.
        if self.gain is None:
            rms = float(np.mean(pcm**2)**0.5)
            self.gain = min(4.0, 0.11 / max(0.01, rms))
        size = 4 * SAMPLE_RATE
        for i in range(0, len(pcm), size):
            block = np.tanh(pcm[i:i+size] * self.gain).astype("<f4").tobytes()
            while not self.stop.is_set():
                try:
                    self.audio.put((chapter, block), timeout=0.5)
                    self.published += len(block) // 8
                    break
                except queue.Full:
                    if time.monotonic() - self.last > 120:
                        self.cancel()
            if self.stop.is_set():
                return


class Studio:
    """Serialize access to the GPU. Shutdown idle model workers after two minutes."""

    def __init__(self):
        self.current = None
        self.condition = threading.Condition()
        self.closed = False
        self.message = "就绪"
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def start(self, options):
        with self.condition:
            if self.current and not self.current.stop.is_set():
                raise ValueError("已有生成任务，请先停止当前播放")
            self.current = Performance(options)
            self.message = "准备生成"
            self.condition.notify()
            return self.current.id

    def run(self):
        pipe = None
        previous = None
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.current != previous,
                                            timeout=120 if pipe else None)
                    if self.closed:
                        return
                    job = self.current
                if job == previous:
                    if pipe:
                        pipe.close()
                        pipe = None
                    continue
                previous = job
                try:
                    if not pipe:
                        self.message = "加载本地模型"
                        pipe = load_pipeline()
                    self.message = "正在生成"
                    stream(pipe, job.publish, job.stop, **job.options, replan_every=2, directions=job.directions,
                           register=lambda x: setattr(job, "session", x))
                except Exception as exc:
                    traceback.print_exc()
                    job.error = str(exc)[:400]
                    job.cancel()
                    if pipe:
                        pipe.close()
                        pipe = None
                finally:
                    self.message = "就绪"
        finally:
            if pipe:
                pipe.close()

    def close(self):
        with self.condition:
            self.closed = True
            if self.current:
                self.current.cancel()
            self.condition.notify()
        self.worker.join()


def validate(data):
    theme = data.get("theme")
    if not isinstance(theme, str) or not 1 <= len(theme.strip()) <= 500:
        raise ValueError("请输入 1 到 500 字的主题")
    bpm = int(data.get("bpm", 96))
    key = str(data.get("key", "D minor")).replace("♯", "#").replace("b", "♭")
    if not 60 <= bpm <= 160 or not re.fullmatch("[A-G][#♭]? (minor|major)", key):
        raise ValueError("请检查速度与调性")
    options = dict(theme=theme.strip(), bpm=bpm, key=key)
    if data.get("seed") is not None:
        seed = int(data["seed"])
        if not 0 <= seed < 2**31:
            raise ValueError("无效种子")
        options["seed"] = seed
    return options


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, body=b"", content_type="application/json", chapter=None):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        if chapter:
            self.send_header("X-Chapter", str(chapter))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # A Stop click aborts the browser's outstanding /next request.
            return

    def allowed(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in {f"localhost:{port}", f"127.0.0.1:{port}"}
                and self.headers.get("Origin") in (None, f"http://{host}")
                and self.headers.get("Sec-Fetch-Site") not in ("cross-site", "same-site"))

    def do_GET(self):
        if not self.allowed():
            return self.reply(403)
        url = urlparse(self.path)
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            return self.reply(200, (ROOT / "web" / name).read_bytes(), mime)
        if url.path == "/favicon.ico":
            return self.reply(204)
        studio = self.server.studio
        if url.path == "/status":
            job = studio.current
            own = job and parse_qs(url.query).get("id") == [job.id]
            return self.reply(200, dict(ready=studio.message == "就绪", message=studio.message,
                                        cues=job.directions.snapshot() if own else []))
        if url.path != "/next":
            return self.reply(404)
        job = studio.current
        if not job or parse_qs(url.query).get("id") != [job.id] or job.stop.is_set():
            return self.reply(410, dict(error=(job.error if job else None) or "演奏已结束"))
        job.last = time.monotonic()
        try:
            chapter, data = job.audio.get(timeout=0.75)
        except queue.Empty:
            return self.reply(204)
        self.reply(200, data, "application/octet-stream", chapter)

    def do_POST(self):
        if not self.allowed():
            return self.reply(403)
        studio = self.server.studio
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError("请求长度错误")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            if self.path == "/start":
                return self.reply(200, {"id": studio.start(validate(body))})
            if self.path == "/steer":
                job = studio.current
                if not job or job.id != body.get("id") or job.stop.is_set():
                    return self.reply(410, dict(error="演奏已结束"))
                return self.reply(200, job.steer(body.get("text"), body.get("position")))
            if self.path == "/stop":
                job = studio.current
                if job and job.id == body.get("id"):
                    job.cancel()
                return self.reply(200, {"stopped": True})
        except (ValueError, TypeError, OverflowError) as error:
            return self.reply(400, dict(error=str(error)))
        self.reply(404)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="Freedom Jam · ACE Music https://acemusic.ai")
    args.add_argument("--port", type=int, default=8765)
    with ThreadingHTTPServer(("127.0.0.1", args.parse_args().port), Handler) as server:
        server.studio = Studio()
        print(f"Freedom Jam  http://127.0.0.1:{server.server_port}/  ·  ACE Music https://acemusic.ai", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.studio.close()
