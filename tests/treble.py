"""Frequency-resolved, reference-based checks for melody and violin modes."""

import json
import sys

import numpy as np
from scipy import fft, signal

from app import dsp
from tests import REPORTS
from tests.changes import STARTS, alternate, region
from tests.violin import make

SR = dsp.SR
BANDS = [
    (0, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 12000),
    (12000, 17000),
    (17000, 21000),
    (2000, 16000),
    (4000, 16000),
]


def fixtures():
    a, b = make()
    yield "example", a, b, STARTS
    a, b = a[: 8 * SR], b[: 8 * SR]
    yield (
        "mono",
        a.mean(1, keepdims=True).repeat(2, 1),
        b.mean(1, keepdims=True).repeat(2, 1),
        STARTS[STARTS < 8],
    )
    x, y, t = alternate()
    yield "quick", x, y, t
    # Ticking percussion in a different position, plus an in-phase upper voice.
    rng = np.random.default_rng(8906)
    sec = np.arange(len(a)) / SR
    bright = signal.sosfilt(
        signal.butter(4, [4300, 17000], btype="bandpass", fs=SR, output="sos"),
        rng.standard_normal(len(a)),
    )
    pulse = np.exp(-((sec + 0.063) % 0.25) / 0.046)
    cymbal = 0.043 * (bright * pulse)[:, None] * np.sqrt([0.4, 1.6])
    chord = (0.012 * np.sin(2 * np.pi * 4890 * sec) + 0.007 * np.sin(2 * np.pi * 8210 * sec))[:, None]
    yield "bright", a, b + (cymbal + chord).astype("f"), STARTS[STARTS < 8]
    yield "center", a, b + (cymbal.mean(1, keepdims=True) + chord).astype("f"), STARTS[STARTS < 8]
    # Uncorrelated, wide stereo hiss with no accompanying solo.
    z = rng.normal(0, 0.006, (4 * SR, 2)).astype("f")
    yield "noise", np.zeros_like(z), z, np.empty(0)


def energy(x):
    n = len(x)
    p = np.abs(fft.rfft(x, axis=0)) ** 2
    p = np.sum(p, axis=1, dtype=np.float64)
    return np.array([p[round(n * lo / SR) : round(n * hi / SR)].sum() for lo, hi in BANDS])


def db(num, den):
    return np.round(10 * np.log10((num + 1e-15) / (den + 1e-15)), 2).tolist()


def profile(a, b, times, violin=False, strength=1.0, noise=0.70):
    x = a + b
    filt, _, _ = dsp.melody_filter(dsp.spectrum(x), x, violin, lambda: None)
    # Infer on the mix only. Freeze the same operator to attribute each component.
    remaining = a - dsp.inverse(filt.apply(dsp.spectrum(a), strength), len(a))
    removed = dsp.inverse(filt.apply(dsp.spectrum(b), strength), len(b))
    out = dsp.denoise(b + remaining - removed, noise)
    ea, eb = energy(a), energy(b)
    report = dict(
        leak=db(energy(remaining), ea),
        loss=db(energy(removed), eb),
        snr=db(eb, energy(out - b)),
        balance=db(ea, eb),
    )
    if len(times):
        take = region(len(a), times, 0, 0.10)
        hp = signal.butter(5, 4000, btype="high", fs=SR, output="sos")

        def cut(z):
            return signal.sosfilt(hp, z, axis=0)[take]

        report["attack_db"] = db(np.sum(cut(remaining) ** 2), np.sum(cut(a) ** 2))
    return report


def evaluate(only=()):
    results = {}
    for name, a, b, t in fixtures():
        if only and name not in only:
            continue
        row = profile(a, b, t)
        results[name] = row
        print(
            name,
            "leak",
            row["leak"],
            "loss",
            row["loss"],
            "snr",
            row["snr"],
            "attack",
            row.get("attack_db"),
            flush=True,
        )
    return {"bands": BANDS, "cases": results}


if __name__ == "__main__":
    record = evaluate([s for s in sys.argv[1:] if not s.startswith("--")])
    baseline = json.loads((dsp.ROOT / "tests/baselines" / "treble_v11.json").read_text(encoding="utf8"))
    for name, row in record["cases"].items():
        prev = baseline["cases"][name]
        if name == "noise":
            assert row["loss"][-1] < -60
            continue
        # Keep enough headroom for modest FFT/numerical differences.
        assert row["leak"][-1] < prev["leak"][-1] - (9 if name == "example" else 1.0), name
        assert row["loss"][-1] < prev["loss"][-1] + 1.2, name
        assert row["snr"][-1] > prev["snr"][-1] + 0.8, name
        assert row["snr"][0] >= prev["snr"][0] - 0.4, name
        assert row["attack_db"] < prev["attack_db"] + 0.4, name
    if len(sys.argv) == 1:
        (REPORTS / "treble_v12.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print("High-band checks passed")
