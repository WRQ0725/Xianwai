"""Bootstrap a Windows source checkout without modifying the system interpreter."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"


def run(*argv):
    subprocess.run(argv, cwd=ROOT, check=True)


def install(name, packages):
    target = RUNTIME / name
    python = target / "Scripts" / "python.exe"
    if (target / "python.exe").exists():
        raise SystemExit("已检测到本机便携环境，不覆盖已有环境。请在单独的源码副本安装。")
    if not python.is_file():
        run(sys.executable, "-B", "-m", "venv", target)
    for file in packages:
        run(python, "-B", "-m", "pip", "install", "--only-binary=:all:", "-r", file)
    run(python, "-B", "-m", "pip", "check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai", action="store_true", help="also install the CUDA PyTorch worker")
    parser.add_argument("--cuda", action="store_true", help="also install CuPy for CUDA 12")
    parser.add_argument(
        "--download", action="store_true", help="fetch missing model files from upstream"
    )
    args = parser.parse_args()
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("请使用 Windows 64 位 CPython 3.12。")
    tmp = RUNTIME / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        TMP=str(tmp),
        TEMP=str(tmp),
        TMPDIR=str(tmp),
        PIP_CACHE_DIR=str(RUNTIME / "cache" / "pip"),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    install("python", ["requirements.txt"] + (["requirements-cuda.txt"] if args.cuda else []))
    if args.ai:
        install("neural", ["requirements-ai.txt"])
    if args.download:
        run(sys.executable, "-B", "-m", "tools.models", "--download", *(["--ai"] if args.ai else []))
    else:
        print("依赖安装完成。模型请按 docs/models.md 安装或校验。")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
