"""Measure leakage and backing damage separately with a mask inferred from the mix only."""

import json
import sys

import numpy as np

from app import dsp
from tests import REPORTS
from tests.violin import make

SR = dsp.SR
# Score times in seconds, including the repeated A at t=2.0.
STARTS = np.array(
    [
        0.75,
        1,
        2,
        2.5,
        3,
        3.5,
        4,
        4.5,
        5,
        6,
        7,
        8,
        8.5,
        9,
        9.5,
        10,
        10.75,
        11,
        12,
        12.5,
        13,
        13.5,
        14,
        14.5,
    ]
)


def alternate():
    """Independent short legato passage, noncentral lead, moving bass and unrelated top line."""
    rng = np.random.default_rng(7541)
    notes = [
        62,
        66,
        69,
        73,
        72,
        74,
        71,
        70,
        62,
        64,
        66,
        68,
        69,
        73,
        75,
        75,
        74,
        72,
        68,
        66,
        67,
        62,
        60,
        62,
    ]
    durations = [0.27, 0.16, 0.25, 0.37, 0.35, 0.18, 0.41, 0.32] * 3
    times = np.cumsum([0.0] + durations)
    count = int((times[-1] + 0.32) * SR)

    def voice(keys, t, pan, tail, vibrato):
        wave = np.zeros((count, 2))
        for f, begin, end in zip(keys, t, t[1:]):
            k = round(begin * SR)
            u = np.arange(min(count - k, round(SR * (end - begin + tail)))) / SR
            amp = np.minimum(1, u / 0.019) * np.clip(1 - (u - end + begin) / tail, 0, 1) ** 1.55
            freq = (
                440
                * 2 ** ((f - 69) / 12)
                * (1 + vibrato * np.sin(2 * np.pi * u * 5.4 + rng.uniform(0, 6)))
            )
            phase = np.cumsum(freq) * (2 * np.pi / SR)
            w = sum(np.sin(h * phase + rng.uniform(0, 6)) / h**0.93 for h in range(1, 12))
            wave[k : k + len(u)] += ((w + 0.05 * rng.normal(size=len(u))) * amp)[:, None] * np.sqrt(
                [1 - pan, 1 + pan]
            )
        return wave.astype("f") * 0.075

    a = voice(notes, times, -0.28, 0.14, 0.012)
    b = voice([48, 43, 45, 50, 46, 51], times[::4], 0.54, 0.12, 0.004) * 0.51
    b += voice([55, 60, 62, 66, 64, 56, 57, 60, 59, 67, 62, 57], times[::2], -0.76, 0.13, 0.005) * 0.38
    return a, b, times[1:-1]


def region(n, times, low, high):
    mask = np.zeros(n, bool)
    for t in times:
        mask[max(round((t + low) * SR), 0) : round((t + high) * SR)] = True
    return mask


def measure(a, b, times, mode, strength=0.96, noise=0.2):
    x = a + b
    filt, _, _ = dsp.melody_filter(dsp.spectrum(x), x, mode == "violin", lambda: None)

    # Freeze the shared linear filter and apply to each reference independently.
    remaining = a - dsp.inverse(filt.apply(dsp.spectrum(a), strength), len(a))
    removed = dsp.inverse(filt.apply(dsp.spectrum(b), strength), len(a))
    result = dsp.denoise(remaining + b - removed, noise)

    def ratio(z, y):
        return round(
            float(
                10
                * np.log10(
                    (np.sum(z * z, dtype=np.float64) + 1e-15) / (np.sum(y * y, dtype=np.float64) + 1e-15)
                )
            ),
            2,
        )

    def metric(idx):
        return {
            "solo_db": ratio(remaining[idx], a[idx]),
            "damage_db": ratio(removed[idx], b[idx]),
            "snr_db": ratio(b[idx], result[idx] - b[idx]),
        }

    m1 = region(len(a), times, 0, 0.10)
    by_note = [
        ratio(remaining[i : i + SR // 10], a[i : i + SR // 10]) for i in np.rint(times * SR).astype(int)
    ]
    return {
        "change": metric(m1),
        "steady": metric(~region(len(a), times, -0.05, 0.17)),
        "full": metric(slice(None)),
        "events": by_note,
    }


def evaluate(quick=False):
    a, b = make()
    samples = {
        "stereo": (a, b, STARTS, "melody", 0.2),
        "violin": (a, b, STARTS, "violin", 0.68),
        "mono": (
            a.mean(1, keepdims=True).repeat(2, 1),
            b.mean(1, keepdims=True).repeat(2, 1),
            STARTS,
            "melody",
            0.2,
        ),
        "weak": (0.55 * a, b, STARTS, "melody", 0.2),
        "fast": (*alternate(), "melody", 0.2),
    }
    record = {}
    for key, (x, y, times, mode, noise) in samples.items():
        if quick and key in ("violin", "weak"):
            continue
        d = measure(x, y, times, mode, noise=noise)
        print(key, d["change"], d["steady"], d["full"], flush=True)
        if key == "stereo":
            print(d["events"], flush=True)
        record[key] = d
    return record


if __name__ == "__main__":
    report = evaluate("--quick" in sys.argv)
    baseline = json.loads(
        (dsp.ROOT / "tests/baselines" / "before_changes.json").read_text(encoding="utf8")
    )
    for name, item in report.items():
        before = baseline[name]["change"]
        after = item["change"]
        assert after["solo_db"] < before["solo_db"] - 5, (name, "lead", after)
        assert after["damage_db"] < before["damage_db"] + 1.0, (name, "backing", after)
        assert after["snr_db"] > before["snr_db"] + 2, (name, "SNR", after)
        assert item["full"]["snr_db"] > baseline[name]["full"]["snr_db"]
    if "--quick" not in sys.argv:
        (REPORTS / "changes.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Note changes passed")
