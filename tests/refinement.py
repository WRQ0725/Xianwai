"""Reference-based A/B for the shipping phrase tracker and both render passes."""

import json

import numpy as np
from scipy import signal

from app import device, dsp, roles
from tests import REPORTS
from tests.changes import STARTS, region
from tests.roles import check, guide_wave, tests
from tests.treble import fixtures

SR = dsp.SR


def trills():
    """25–45 ms turns with changing odd/even partials and an independent backing."""
    n = SR * 8
    t = np.arange(n) / SR
    pitch = np.array([1245, 1480, 1175, 1319, 1047, 1397, 1319, 1568])[np.floor(t).astype(int)]
    times = np.arange(0.23, 7.7, 0.37)
    fast = np.zeros(n)
    for j, at in enumerate(times):
        fast = np.maximum(fast, np.clip(np.minimum(t - at, at + 0.025 + 0.01 * (j % 3) - t) * 270, 0, 1))
    phase = 2 * np.pi / SR * np.cumsum(pitch * 2 ** (-fast / 6) * (1 + 0.005 * np.sin(t * 32)))
    a = 0.20 * np.sin(phase) + 0.025 * np.sin(3 * phase)
    a += fast * (0.049 * np.sin(5 * phase) + 0.03 * np.sin(4 * phase) + 0.017 * np.sin(7 * phase))
    a *= np.clip(np.minimum(t, 8 - t) * 80, 0, 1)
    # Stereo room with different reflections for the two channels.
    rng = np.random.default_rng(1083)
    impulse = rng.normal(size=(SR // 2, 2)) * np.exp(-np.arange(SR // 2)[:, None] / 3700)
    impulse[:700] = 0
    impulse *= 0.43 / np.linalg.norm(impulse, axis=0)
    impulse[0] = [1, 1]
    solo = signal.fftconvolve(a[:, None], impulse, axes=0)[:n].astype("f")
    chord = (
        np.sin(2 * np.pi * 220 * t)
        + 0.56 * np.sin(2 * np.pi * 330 * t)
        + 0.25 * np.sin(2 * np.pi * 988 * t)
    )
    cymbals = signal.sosfilt(
        signal.butter(4, [4500, 15500], fs=SR, btype="bandpass", output="sos"), rng.normal(size=n)
    )
    bed = (0.068 * chord + 0.018 * cymbals * np.exp(-((t + 0.02) % 0.25) / 0.06))[:, None] * [1, 0.87]
    return solo, bed.astype("f"), times


def examples():
    a, b, t = trills()
    yield "trills", a, b, t, a[: SR * 2], "mix"
    for tag, a, b, r, kind in tests():
        yield tag, a, b, STARTS[STARTS < len(a) / SR], r, kind
        if tag == "same_mono":
            yield "mono_guide", a, b, STARTS, guide_wave(), "guide"
    for tag, a, b, t in fixtures():
        if tag in ("quick", "bright", "center", "example", "noise"):
            yield tag, a, b, t, None, None


def db(a, b):
    return round(
        float(
            10 * np.log10((np.sum(a * a, dtype="d") + 1.0e-15) / (np.sum(b * b, dtype="d") + 1.0e-15))
        ),
        2,
    )


def run():
    result = {}
    gpu, name = device.gpu()
    dev = gpu or device.CPU
    print(name, flush=True)
    band = signal.butter(5, [4000, 16000], btype="bandpass", fs=SR, output="sos")
    for tag, a, b, t, r, kind in examples():
        x = a + b
        if kind == "guide":
            ref = roles.melody_guide(r, False, check, lambda *a: None)
        else:
            ref = roles.reference(r, kind, False, check) if kind else None
        obs = roles.scan(x, False, check, lambda *a: None)
        p = roles.decide(obs, check, ref)
        old = roles.render(x, p, 0, 1.0, check, dev)[0]
        new = roles.render(x, p, 0, 1.0, check, dev, True)[0]
        assert np.isfinite(new).all() and new.shape == x.shape
        turns = region(len(a), t, -0.015, 0.08)

        def high(err):
            return signal.sosfilt(band, err, axis=0)[turns]

        values = dict(
            before=db(b, a - old),
            after=db(b, a - new),
            turn_high_improvement=db(high(a - old), high(a - new)),
        )
        if tag in ("two_players", "external", "same_mono", "mono_guide"):
            rest = slice(4 * SR, 8 * SR)
            values["removed_in_rest"] = round(float(np.sum(new[rest] ** 2) / np.sum(b[rest] ** 2)), 6)
        if tag in ("two_players", "trills", "hall"):
            cpu = roles.render(x, p, 0, 1.0, check, device.CPU, True)[0]
            values["cpu_difference"] = float(np.max(abs(new - cpu)))
            assert values["cpu_difference"] < 0.002
        result[tag] = values
        print(tag, values, flush=True)
    device.release(dev)
    assert result["two_players"]["removed_in_rest"] < 0.05
    assert result["mono_guide"]["removed_in_rest"] < 0.05
    assert result["trills"]["turn_high_improvement"] > 1
    assert result["hall"]["after"] > result["hall"]["before"]
    (REPORTS / "refinement.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
