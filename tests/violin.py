"""Reproducible listening fixture using CC0 VSCO 2 CE samples. No score goes into the separator."""

import numpy as np
import soundfile as sf

from app.dsp import ROOT, SR, separate

D = ROOT / "runtime" / "notes"


def make():
    solo = np.zeros((SR * 16, 2), "f")
    bed = np.zeros_like(solo)
    samples = {}
    for f in D.glob("*.wav"):
        section = f.name.startswith("VlnEns")
        name = f.stem.split("_")[-2]
        m = "C D EF G A B".index(name[0]) + (int(name[1]) + 1 + section) * 12
        x = sf.read(f, dtype="float32")[0].mean(1)
        start = max(0, np.argmax(np.abs(x) > 0.025 * np.max(np.abs(x))) - 640)
        samples[(m, section)] = x[start:]
    if not samples:
        raise FileNotFoundError("缺少可选的 VSCO 测试采样。请参阅 tests/README.md。")

    def play(dst, sec, midi, duration, pan, level):
        section = dst is bed
        src = min((k for k, s in samples if s == section), key=lambda k: abs(k - midi))
        x = samples[(src, section)]
        size = min(int(SR * (duration + 0.115)), len(dst) - round(sec * SR))
        t = np.arange(size) / SR
        y = np.interp(np.arange(size) * 2 ** ((midi - src) / 12), np.arange(len(x)), x)
        env = np.minimum(np.clip(t / 0.045, 0, 1), np.clip((duration + 0.115 - t) / 0.15, 0, 1))
        y = level * env * y / (np.std(y) + 1e-6)
        dst[round(sec * SR) : round(sec * SR) + size] += y[:, None] * np.sqrt([1 - pan, 1 + pan])

    for i, (lo, hi) in enumerate(
        [(57, 64), (53, 60), (55, 62), (52, 59), (57, 64), (53, 60), (55, 62), (57, 64)]
    ):
        play(bed, i * 2, lo, 1.99, -0.58, 0.42)
        play(bed, i * 2 + 0.03, hi, 1.93, 0.63, 0.4)
    melody = [
        ([76, 79, 81], [0.75, 0.25, 1]),
        ([81, 79, 77, 76], [0.5] * 4),
        ([74, 76, 79], [0.5, 0.5, 1]),
        ([76, 74], [1.0, 1.0]),
        ([72, 76, 81, 83], [0.5] * 4),
        ([84, 81, 77], [0.75, 0.25, 1]),
        ([79, 77, 76, 74], [0.5] * 4),
        ([76, 81], [0.5, 1.4]),
    ]
    sec = 0.0
    for notes, lengths in melody:
        for m, d in zip(notes, lengths):
            play(solo, sec, m, d, 0.04, 0.86)
            sec += d
    for track in (solo, bed):
        for delay, level in [(31, 0.08), (59, 0.05), (83, 0.04), (143, 0.03)]:
            n = round(SR * delay / 1000)
            track[n:] += track[:-n, ::-1] * level
    mul = 0.91 / np.max(np.abs(solo + bed))
    return solo * mul, bed * mul


def compare(solo, bed, estimate):
    def db(a, b):
        return round(float(10 * np.log10(np.sum(a**2) / np.sum(b**2))), 2)

    gain = np.linalg.lstsq(np.stack([solo.ravel(), bed.ravel()], axis=1), estimate.ravel(), rcond=None)[
        0
    ]
    return dict(
        before=db(bed, solo),
        after=db(bed, estimate - bed),
        lead_gain_dB=db(solo * gain[0], solo),
        bed_gain_dB=db(bed * gain[1], bed),
        residue=db(estimate - gain[0] * solo - gain[1] * bed, bed),
    )


if __name__ == "__main__":
    a, b = make()
    sf.write(str(ROOT / "app" / "duet.wav"), a + b, SR, subtype="PCM_24")
    for name, x, y in [
        ("stereo", a, b),
        ("mono", a.mean(1, keepdims=True).repeat(2, 1), b.mean(1, keepdims=True).repeat(2, 1)),
        ("quiet", a * 0.55, b),
    ]:
        z, p = separate(x + y, "melody", 0.96, lambda: None)
        print(name, compare(x, y, x + y - z), np.round(p[0][::43]), flush=True)
