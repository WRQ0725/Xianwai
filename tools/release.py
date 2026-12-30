"""Build a source-only archive from a reviewed list. No Git operations or uploads."""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "tools/source-files.txt"
NAME = "Xianwai-1.8-source"
# Approve each individual public media file. Everything else must be small UTF-8 text.
ASSETS = {
    "app/duet.wav": "944cf29e677cab325039a864a1fb4d3d4da858614407848aef9bd463d2786c8b",
    "docs/preview.png": "ecfc4ea421940d3c994399ac910e46e5bc68398a062e3e4865c1822ea0308ead",
}
TEXT = {".py", ".js", ".css", ".html", ".md", ".txt", ".json", ".bib", ".yml", ".toml", ".cmd"}


def manifest():
    paths = LIST.read_text(encoding="utf-8").splitlines()
    if len(paths) != len(set(p.casefold() for p in paths)):
        raise ValueError("Duplicate release entry")
    for name in paths:
        path = Path(name)
        if (
            not name
            or name != path.as_posix()
            or not re.fullmatch(r"[\w./-]+", name)
            or path.is_absolute()
            or ".." in path.parts
            or path.parts[0] in {".git", "runtime", "models", "output", "dist"}
        ):
            raise ValueError(f"Invalid source path: {name}")
        if (
            name not in ASSETS
            and name not in {".gitignore", ".gitattributes"}
            and path.suffix not in TEXT
        ):
            raise ValueError(f"Disallowed extension: {name}")
    return sorted(paths)


def ignore_file(paths):
    dirs = {d.as_posix() for name in paths for d in Path(name).parents if d != Path(".")}
    lines = [
        "# Generated from tools/source-files.txt by python -m tools.release --write-ignore",
        "# Deny new files by default, including recordings, caches, weights and builds.",
        "*",
    ]
    return "\n".join(lines + ["!/" + d + "/" for d in sorted(dirs)] + ["!/" + p for p in paths]) + "\n"


def check(paths):
    items = {}
    for name in paths:
        path = ROOT / name
        if (
            path.resolve() != path
            or not path.is_file()
            or path.stat().st_size > (5_000_000 if name in ASSETS else 512_000)
        ):
            raise ValueError(f"Missing, linked or oversized file: {name}")
        data = path.read_bytes()
        if name in ASSETS:
            if hashlib.sha256(data).hexdigest() != ASSETS[name]:
                raise ValueError(f"Review changed media: {name}")
        else:
            text = data.decode("utf-8-sig")
            if "\0" in text or re.search(
                r"(?i)\b[A-Z]:[\\/](?![\\/])|(?:ghp_|github_pat_|sk-)[\w-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----",
                text,
            ):
                raise ValueError(f"Check for private data: {name}")
            if path.suffix == ".md":
                for dest in re.findall(r"\]\(([^)]+)\)", text):
                    link = urlsplit(dest)
                    if link.scheme or not link.path:
                        continue
                    target = (path.parent / unquote(link.path)).resolve().relative_to(ROOT).as_posix()
                    if target not in paths and not any(p.startswith(target + "/") for p in paths):
                        raise ValueError(f"Broken relative link in {name}: {dest}")
            elif path.suffix == ".py":
                compile(text, name, "exec")
            elif path.suffix == ".json":
                json.loads(text)
        items[name] = data
    return items


def package(items):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        for name, data in items.items():
            meta = ZipInfo(NAME + "/" + name)
            meta.create_system = 3
            meta.external_attr = 0o100644 << 16
            z.writestr(meta, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    payload = buffer.getvalue()
    checksum = hashlib.sha256(payload).hexdigest()
    out = ROOT / "dist"
    if out.resolve() != out:
        raise ValueError("The output directory must be inside the project")
    out.mkdir(exist_ok=True)
    archive = out / f"{NAME}-{checksum[:10]}.zip"
    for path, data in (
        (archive, payload),
        (archive.with_suffix(".zip.sha256"), f"{checksum}  {archive.name}\n".encode()),
    ):
        if path.exists():
            if path.is_symlink() or path.read_bytes() != data:
                raise FileExistsError(path)
        else:
            with path.open("xb") as stream:
                stream.write(data)
    print(archive.name, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-ignore", action="store_true", help="sync .gitignore from the manifest")
    parser.add_argument("--check", action="store_true", help="validate without writing a ZIP")
    args = parser.parse_args()
    paths = manifest()
    ignore = ROOT / ".gitignore"
    expected = ignore_file(paths)
    if args.write_ignore:
        ignore.write_text(expected, encoding="utf8", newline="\n")
    if ignore.read_text(encoding="utf8") != expected:
        raise ValueError("Sync .gitignore with --write-ignore")
    items = check(paths)
    print(f"Verified {len(items)} files")
    if not args.check:
        package(items)


if __name__ == "__main__":
    main()
