"""弦外 · standalone loopback-only workstation."""

import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

BASE = Path(__file__).resolve().parent
RUN = BASE / "runtime"
TMP = RUN / "tmp"
TMP.mkdir(exist_ok=True, parents=True)
os.chdir(BASE)
for key in ("TMP", "TEMP", "TMPDIR"):
    os.environ[key] = str(TMP)
tempfile.tempdir = str(TMP)
os.environ["XDG_CACHE_HOME"] = str(RUN / "cache")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

from app import engine
from app.engine import OUTPUT, STEMS

OUTPUT.mkdir(exist_ok=True)
TOKEN = "/" + secrets.token_urlsafe(22) + "/"
state = {"state": "idle"}
busy = threading.Lock()
stop = threading.Event()
last_access = time.monotonic()
files = {}
STATIC = {
    "": ("index.html", "text/html; charset=utf-8"),
    "ui.css": ("ui.css", "text/css"),
    "ui.js": ("ui.js", "text/javascript; charset=utf-8"),
    "duet.wav": ("duet.wav", "audio/wav"),
}


def history():
    items = []
    for folder in sorted(OUTPUT.iterdir(), reverse=True):
        if not re.match(r"^\d{8}_\d{6}_.+_[a-f0-9]{8}$", folder.name) or not folder.is_dir():
            continue
        if not folder.resolve().is_relative_to(OUTPUT.resolve()):
            continue
        try:
            key = folder.name[-8:]
            if not all((folder / f"{s}.wav").is_file() for s in STEMS):
                continue
            files[key] = folder
            stamp = folder.name
            when = f"{stamp[4:6]} / {stamp[6:8]}　{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
            items.append(dict(id=key, name=stamp[16:-9], date=stamp[:8], when=when))
        except OSError:
            continue
    return items


def update(percent, msg):
    global state
    state = dict(state="running", percent=round(percent), message=msg)


def check():
    if stop.is_set():
        raise engine.Cancelled()


def log():
    with (RUN / "error.log").open("a", encoding="utf8") as f:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), file=f)
        traceback.print_exc(file=f)


def task(work, path, name, options):
    global state
    try:
        key = secrets.token_hex(4)
        out, meta = engine.process(path, Path(work.name), name, key, options, update, check)
        files[key] = out
        result = dict(state="done", id=key)
    except engine.Cancelled:
        result = dict(state="cancelled")
    except Exception as e:
        log()
        result = dict(state="error", message=str(e)[:240] or "处理失败，详见 runtime/error.log")
    finally:
        try:
            work.cleanup()
        except OSError:
            log()
        state = result
        busy.release()


def guidance(query, options):
    kind = query.get("reference", "none")
    size = int(query.get("refBytes", 0))
    if (
        kind not in ("none", "file", "mix", "guide")
        or not 0 <= size <= 512 * 1024**2
        or (kind in ("file", "guide")) != (size > 0)
    ):
        raise ValueError("请提供有效的参考文件，最大 512 MB。")
    if kind != "none":
        if options["mode"] == "voice":
            raise ValueError("参考音色适用于器乐，请切换模式。")
        start = float(query.get("refStart", 0))
        seconds = float(query.get("refSeconds", 10))
        if not 0 <= start <= 86400 or not 1 <= seconds <= 30:
            raise ValueError("参考起点须为非负数，参考时长为 1 至 30 秒。")
        options.update(reference=kind, refStart=start, refSeconds=seconds)
        if kind == "guide":
            options.update(refStart=options["start"], refSeconds=options["seconds"])
    regions = []
    for pair in filter(None, query.get("protect", "").replace("，", ",").split(",")):
        try:
            a, b = map(float, pair.split("-"))
            if not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= 102400):
                raise ValueError
        except ValueError:
            raise ValueError("保留区间请按起止秒数填写，例如 12-18, 40-51。")
        regions.append((a, b))
    if len(regions) > 100:
        raise ValueError("最多支持 100 个保留区间。")
    if regions:
        options["protect"] = regions
    return size


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def authorize(self):
        global last_access
        url = urlsplit(self.path)
        if (
            self.headers.get("Host") != self.server.localhost
            or not url.path.startswith(TOKEN)
            or self.headers.get("Origin", "http://" + self.server.localhost)
            != "http://" + self.server.localhost
        ):
            self.send_error(403)
            return False
        self.route = url.path[len(TOKEN) :]
        self.query = {k: v[0] for k, v in parse_qs(url.query).items()}
        last_access = time.monotonic()
        return True

    def reply(self, obj, status=200):
        s = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(s)))
        self.end_headers()
        self.wfile.write(s)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        super().end_headers()

    def stream(self, path, mime, download=None):
        if not path.is_file() or not path.resolve().is_relative_to(BASE):
            return self.send_error(404)
        size = path.stat().st_size
        start, end = 0, size - 1
        spec = self.headers.get("Range")
        if spec:
            span = re.fullmatch(r"bytes=(\d+)-(\d*)", spec)
            if not span:
                return self.send_error(416)
            start = int(span[1])
            end = min(int(span[2] or end), end)
            if start > end:
                return self.send_error(416)
        self.send_response(206 if spec else 200)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        if spec:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(download))
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                data = f.read(min(256 * 1024, remaining))
                if not data:
                    break
                self.wfile.write(data)
                remaining -= len(data)

    def do_GET(self):
        if not self.authorize():
            return
        if self.route in STATIC:
            f, mime = STATIC[self.route]
            return self.stream(BASE / "app" / f, mime)
        if self.route == "history":
            return self.reply(history())
        if self.route == "state":
            return self.reply(state)
        out = files.get(self.query.get("id"))
        if out is not None:
            if self.route == "result":
                return self.stream(out / "分析.json", "application/json; charset=utf-8")
            if self.route == "wav" and self.query.get("track") in ("0", "1", "2"):
                filename = STEMS[int(self.query["track"])] + ".wav"
                download = out.name[16:-9] + " - " + filename if self.query.get("save") else None
                return self.stream(out / filename, "audio/wav", download)
        self.send_error(404)

    def do_POST(self):
        if not self.authorize():
            return
        if self.route == "cancel":
            stop.set()
            return self.reply({})
        if self.route == "folder":
            folder = files.get(self.query.get("id"), OUTPUT)
            if os.name == "nt" and folder.is_dir():
                os.startfile(str(folder))
            return self.reply({})
        if self.route != "process":
            return self.send_error(404)
        if not busy.acquire(blocking=False):
            return self.reply({"message": "已有任务正在运行。"}, 409)
        work = None
        unread = 0
        try:
            stop.clear()
            q = self.query
            total = unread = int(self.headers.get("Content-Length", "0"))
            options = dict(mode=q["mode"])
            if q.get("neural") == "1":
                options["neural"] = True
                clarity = int(q.get("clarity", "100"))
                if not 0 <= clarity <= 100:
                    raise ValueError("伴奏高频保留须在 0 到 100 之间")
                options["clarity"] = clarity
            if q["mode"] not in engine.MODES:
                raise ValueError("请选择分离模式")
            for key, top in [("noise", 100), ("strength", 100), ("start", 86400), ("seconds", 16000)]:
                value = int(q[key])
                if not 0 <= value <= top:
                    raise ValueError("参数超出可用范围")
                options[key] = value
            size = guidance(q, options)
            if total < size or total > shutil.disk_usage(TMP).free - 32_000_000:
                raise ValueError("上传不完整或磁盘空间不足")
            work = tempfile.TemporaryDirectory(dir=TMP, prefix="job-")
            self.connection.settimeout(75)

            def receive(path, remaining):
                nonlocal unread
                with path.open("wb") as f:
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("本机文件读取中断")
                        f.write(chunk)
                        remaining -= len(chunk)
                        unread -= len(chunk)

            if size:
                receive(Path(work.name) / "reference.bin", size)
            if q.get("demo") == "true":
                path = BASE / "app" / "duet.wav"
                name = "弦乐练习曲 · 示例.wav"
            elif q.get("reuse"):
                folder = files.get(q["reuse"])
                if not folder or not folder.resolve().is_relative_to(OUTPUT.resolve()):
                    raise ValueError("请重新选择已完成的原曲。")
                path = folder / "原曲.wav"
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("原曲文件位置无效。")
                record = json.loads((folder / "分析.json").read_text(encoding="utf-8"))
                name = record["name"]
                options["reuse"] = q["reuse"]
            else:
                name = q.get("name", "音频")[:240]
                if total <= size:
                    raise ValueError("请选择要处理的原曲。")
                path = Path(work.name) / "source.bin"
                receive(path, total - size)
            update(1, "准备分离")
            threading.Thread(target=task, args=(work, path, name, options), daemon=False).start()
        except Exception as e:
            if work:
                work.cleanup()
            busy.release()
            # Windows resets sockets with unread POST data. Drain small rejected
            # requests so that the local client can receive the validation error.
            if 0 < unread <= 4 * 1024**2:
                try:
                    self.connection.settimeout(2)
                    self.rfile.read(unread)
                except OSError:
                    pass
            return self.reply({"message": str(e)}, 400)
        self.reply({"accepted": True}, 202)


class Server(ThreadingHTTPServer):
    def handle_error(self, request, addr):
        if not issubclass(sys.exc_info()[0], (ConnectionError, TimeoutError)):
            log()


def open_window(url):
    for env, rel in [
        ("PROGRAMFILES(X86)", "Microsoft/Edge/Application/msedge.exe"),
        ("PROGRAMFILES", "Google/Chrome/Application/chrome.exe"),
        ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
    ]:
        exe = Path(os.environ.get(env, "")) / rel
        if exe.is_file():
            subprocess.Popen(
                [
                    str(exe),
                    "--app=" + url,
                    "--user-data-dir=" + str(RUN / "browser"),
                    "--disk-cache-dir=" + str(RUN / "cache"),
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--disable-extensions",
                    "--window-size=1210,860",
                ]
            )
            return
    webbrowser.open(url)


def main():
    with Server(("127.0.0.1", 0), Handler) as server:
        server.localhost = "127.0.0.1:" + str(server.server_address[1])
        url = "http://" + server.localhost + TOKEN
        if "--server" in sys.argv:
            print(url, flush=True)
        else:
            open_window(url)
        server.timeout = 1
        while busy.locked() or time.monotonic() - last_access < 180:
            server.handle_request()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log()
        if "--server" in sys.argv:
            raise
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, "请查看 runtime/error.log", "弦外 · 启动失败", 16)
