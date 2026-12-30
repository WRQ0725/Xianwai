"""Check installed model files, optionally download missing weights from publishers."""

import argparse
import os
import shutil
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from app.weights import DIRECTORY, MODELS, verify


def download_once(key, url):
    spec = MODELS[key]
    dest = DIRECTORY / spec["filename"]
    if dest.exists():
        return verify(key)
    DIRECTORY.mkdir(exist_ok=True)
    if shutil.disk_usage(DIRECTORY).free < spec["size"] + 10_000_000:
        raise OSError("模型目录空间不足")
    request = Request(
        url, headers={"User-Agent": "Xianwai-model-setup", "Accept": "application/octet-stream"}
    )
    print(f"正在下载 {dest.name}  ·  {spec['source']}", flush=True)
    tmp = None
    try:
        with urlopen(request, timeout=90) as source:
            if not source.geturl().startswith("https://"):
                raise ValueError("下载地址未使用 HTTPS")
            with NamedTemporaryFile(dir=DIRECTORY, suffix=".part", delete=False) as stream:
                tmp = Path(stream.name)
                total = 0
                while chunk := source.read(1024**2):
                    total += len(chunk)
                    if total > spec["size"]:
                        raise ValueError("下载大小超过清单，已停止")
                    stream.write(chunk)
        verify(key, tmp)
        # Publish exclusively, even if another setup process won the race.
        if os.name == "nt":
            tmp.rename(dest)
        else:
            os.link(tmp, dest)
        return dest
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def fetch(key):
    for attempt in range(3):
        try:
            spec = MODELS[key]
            url = spec.get("fallback_url", spec["url"]) if attempt == 1 else spec["url"]
            return download_once(key, url)
        except (OSError, HTTPException) as exc:
            if isinstance(exc, (FileExistsError, PermissionError)) or (
                isinstance(exc, HTTPError) and exc.code < 500
            ):
                raise
            if attempt == 2:
                raise
            print("下载连接中断，正在重试…", flush=True)
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download missing files only")
    parser.add_argument("--ai", action="store_true", help="include MVSep and Banquet (noncommercial)")
    parser.add_argument("--only", choices=MODELS, help="select a single model instead of a group")
    args = parser.parse_args()
    if args.only and args.ai:
        parser.error("use either --only or --ai")
    failed = False
    for key, spec in MODELS.items():
        if args.only:
            if key != args.only:
                continue
        elif spec["group"] == "ai" and not args.ai:
            continue
        print(spec["notice"], flush=True)
        try:
            path = fetch(key) if args.download else verify(key)
            print("SHA-256 OK", path.name)
        except (OSError, ValueError, HTTPException) as error:
            print(f"{spec['filename']}  {error}")
            if args.download:
                print("请查看 docs/models.md 手动安装。")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
