"""Shared model catalog for inference and the explicit download utility."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
DIRECTORY = ROOT / "models"


def verify(key, candidate=None):
    spec = MODELS[key]
    path = DIRECTORY / spec["filename"] if candidate is None else Path(candidate)
    if not path.is_file():
        raise FileNotFoundError(f"缺少模型 {spec['filename']}，请查看 docs/models.md。")
    if path.stat().st_size == spec["size"]:
        with path.open("rb") as stream:
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(4 * 1024**2), b""):
                checksum.update(block)
        if checksum.hexdigest() == spec["sha256"]:
            return path
    raise ValueError(f"模型校验失败 {spec['filename']}，请核对 docs/models.md。")
