"""Reference, identity swaps, rests, hard negatives and reverberation."""

import json

import numpy as np
from scipy import signal

from app import dsp, roles
from tests import REPORTS
from tests.violin import compare, make

SR = dsp.SR
rest = slice(4 * SR, 8 * SR)


def check():
    pass


def guide_wave():
    # Follow the test score with a pure sine, without using either stem waveform.
    notes = [76, 79, 81, 81, 79, 77, 76, 0, 72, 76, 81, 83, 84, 81, 77, 79, 77, 76, 74, 76, 81]
    durations = [3, 1, 4, 2, 2, 2, 2, 16, 2, 2, 2, 2, 3, 1, 4, 2, 2, 2, 2, 2, 6]
    segments = []
    for note, d in zip(notes, durations):
        t = np.arange(d * SR // 4) / SR
        env = np.clip(np.minimum(t, d / 4 - t) * 55, 0, 1)
        segments.append(
            0.25 * env * np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * t)
            if note
            else np.zeros_like(t)
        )
    return np.concatenate(segments).astype("f")[:, None].repeat(2, 1)


def tests():
    a, b = make()
    # Two violin lines from exactly the same recorded sample set. Different
    # positions, melody hand-off and an exposed second player in the middle.
    y = np.roll(a, 6 * SR, axis=0).mean(1)[:, None] * np.sqrt([1.6, 0.4]).astype("f")
    y[: 3 * SR] = 0
    x = a.mean(1)[:, None] * np.sqrt([0.55, 1.45]).astype("f") * 0.74
    x[rest] = 0
    yield "two_players", x, y, x[: 3 * SR], "mix"

    def mono(s):
        return s.mean(1, keepdims=True).repeat(2, 1)

    yield "same_mono", mono(x), mono(y), mono(x[: 3 * SR]), "mix"
    # External reference uses different notes from the target excerpt.
    x = 0.70 * a[: 8 * SR].copy()
    x[rest] = 0
    yield "external", x, b[: 8 * SR], a[8 * SR :], "file"
    yield "mono_external", mono(x), mono(b[: 8 * SR]), a[8 * SR :], "file"
    rng = np.random.default_rng(887)
    impulse = rng.normal(size=(SR, 2)) * np.exp(-np.arange(SR)[:, None] / 6300)
    impulse *= 0.29 / np.linalg.norm(impulse, axis=0)
    impulse[:960] = 0
    impulse[0] = [1.06, 0.94]
    x = signal.fftconvolve(a[: 8 * SR], impulse, axes=0)[: 8 * SR].astype("f")
    import soundfile as sf

    bed = sf.read(dsp.ROOT / "runtime/quart.wav", dtype="float32")[0][: len(x), None].repeat(2, axis=1)
    bed *= 0.62 * a[: 8 * SR].std() / bed.std()
    yield "hall", x, bed, a[8 * SR :], "file"


def run():
    report = {}
    for name, x, y, r, kind in tests():
        mix = x + y
        obs = roles.scan(mix, False, check, lambda *a: None)
        ref = roles.reference(r, kind, False, check)
        report[name] = {}
        modes = ["v12", "automatic", "reference"]
        if name in ("same_mono", "two_players"):
            modes.append("guide")
        for tag in modes:
            if tag == "v12":
                z, _ = dsp.separate(mix, "melody", 1.0, check)
            else:
                hint = ref if tag == "reference" else None
                if tag == "guide":
                    hint = roles.melody_guide(guide_wave(), False, check, lambda *a: None)
                plan = roles.decide(obs, check, hint)
                z, _ = roles.render(mix, plan, 0, 1.0, check)
            assert np.isfinite(z).all()
            stats = compare(x, y, mix - z)
            if not x[rest].any():
                stats["rest_fraction"] = round(float(np.sum(z[rest] ** 2) / np.sum(y[rest] ** 2)), 6)
            print(name, tag, stats, flush=True)
            report[name][tag] = stats
    same = report["two_players"]
    assert same["reference"]["after"] > same["v12"]["after"] + 5
    assert same["reference"]["rest_fraction"] < 0.05
    assert report["same_mono"]["guide"]["after"] > report["same_mono"]["v12"]["after"] + 3
    assert report["same_mono"]["guide"]["rest_fraction"] < 0.05
    # Silence and samples too short to decode must not produce a false melody.
    tiny = np.zeros((200, 2), "f")
    plan = roles.decide(roles.scan(tiny, False, check, lambda *a: None), check)
    assert not plan.phrases and not roles.render(tiny, plan, 0, 1.0, check)[0].any()
    try:
        roles.reference(np.zeros((SR * 2, 2), "f"), "file", False, check)
        raise AssertionError("silent reference accepted")
    except ValueError:
        pass
    (REPORTS / "roles.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
