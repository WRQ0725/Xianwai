"""End-to-end Windows audio and video regression tests."""

import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
import soundfile as sf

from app import dsp, engine
from tests import REPORTS
from tests.violin import compare, make


def run():
    root = dsp.ROOT
    fixture = root / "app" / "duet.wav"
    a, b = make()
    expected = a + b
    report = {}
    with tempfile.TemporaryDirectory(dir=root / "runtime" / "tmp") as tmp:
        temp = Path(tmp)
        video = temp / "弦乐 test.mp4"
        subprocess.run(
            [
                ff.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=160x90:r=12",
                "-i",
                str(fixture),
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                str(video),
            ],
            check=True,
        )
        long = temp / "long.wav"
        sf.write(str(long), np.concatenate([expected] * 2), dsp.SR)
        for tag, path, mode, start, seconds, noise in [
            ("demo", fixture, "auto", 0, 0, 20),
            ("video", video, "violin", 3, 6, 0),
            ("stream", long, "melody", 0, 0, 0),
            ("voice", fixture, "voice", 0, 7, 0),
        ]:
            work = temp / tag
            work.mkdir()
            out, meta = engine.process(
                path,
                work,
                path.name,
                tag,
                dict(mode=mode, start=start, seconds=seconds, strength=96, noise=noise),
                lambda p, s: print(round(p), s, flush=True),
                lambda: None,
                temp,
            )
            x, y, z = [sf.read(str(out / (stem + ".wav")), dtype="float32")[0] for stem in engine.STEMS]
            assert x.shape == y.shape == z.shape == (meta["samples"], 2)
            assert all(np.isfinite(w).all() and np.abs(w).max() < 1 for w in (x, y, z))
            assert meta["samples"] == (seconds or (32 if tag == "stream" else 16)) * dsp.SR
            err = float(np.abs(x - y - z).max())
            if not noise:
                assert err < 2e-6, err
            report[tag] = dict(
                mode=meta["mode"],
                duration=meta["duration"],
                seconds=meta["elapsed"],
                peak_error=err,
                probe=meta["probe"],
            )
            if tag == "demo":
                assert meta["mode"] == "melody"
                report[tag].update(compare(a, b, y / meta["gain"]))
                assert report[tag]["after"] > 5
            print(tag, report[tag], flush=True)
    for name, x, y in [
        ("mono", a.mean(1, keepdims=True).repeat(2, 1), b.mean(1, keepdims=True).repeat(2, 1)),
        ("quiet", a * 0.55, b),
    ]:
        z, p = dsp.separate(x + y, "melody", 0.96, lambda: None)
        report[name] = compare(x, y, dsp.denoise(x + y - z, 0.2))
    x = a.copy()
    rest = slice(4 * dsp.SR, 8 * dsp.SR)
    x[rest] = 0.0
    z, _ = dsp.separate(x + b, "melody", 0.96, lambda: None)
    report["pause_removed_power_fraction"] = round(float(np.sum(z[rest] ** 2) / np.sum(b[rest] ** 2)), 5)
    assert report["pause_removed_power_fraction"] < 0.2
    backing = sf.read(root / "runtime" / "quart.wav", dtype="float32")[0][: 8 * dsp.SR]
    backing = backing[:, None].repeat(2, 1)
    backing *= 0.6 * a.std() / backing.std()
    x = a[: len(backing)]
    z, _ = dsp.separate(x + backing, "melody", 0.96, lambda: None)
    report["quartet_mix"] = compare(x, backing, dsp.denoise(x + backing - z, 0.2))
    # A single co-located unison has no uniquely identifiable split.
    y = 0.6 * x
    z, _ = dsp.separate(x + y, "melody", 0.96, lambda: None)
    report["unison_after_db"] = round(float(10 * np.log10(np.sum(y**2) / np.sum((x - z) ** 2))), 2)
    x = np.zeros((44100, 2), "f")
    z, p = dsp.separate(x, "melody", 0.96, lambda: None)
    assert np.count_nonzero(z) == 0
    report["silence"] = "ok"
    np.random.seed(42)
    noise = np.random.normal(size=(dsp.SR * 3, 2)).astype("f") * 0.001
    reduced = dsp.denoise(noise, 0.55)
    report["white_noise_db"] = round(float(20 * np.log10(np.std(reduced) / np.std(noise))), 3)
    assert report["white_noise_db"] < 0
    print(report)
    (REPORTS / "tests.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    run()
