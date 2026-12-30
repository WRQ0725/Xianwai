"""Cross-register lead tracking and accompaniment stability on known stems."""

import json

import numpy as np
from scipy import signal

from app import device, dsp, roles
from tests import REPORTS
from tests.roles import check

sr = dsp.SR


def fixture():
    rng = np.random.default_rng(123)

    def pipe(pitch, t, low):
        phase = np.cumsum(pitch * (1 + 0.009 * np.sin(2 * np.pi * 5.32 * t))) * (2 * np.pi / sr)
        a = np.sin(phase) + (0.48 if low else 0.021) * np.sin(phase * 2.0)
        a += (0.25 if low else 0.055) * np.sin(phase * 3.0)
        a += 0.054 * np.sin(phase * 5.0)
        if low:
            a += 0.06 * np.sin(phase * 9.0) + 0.095 * np.sin(phase * 13.0) + 0.062 * np.sin(phase * 15.0)
        env = 0.76 + 0.22 * np.sin(2 * np.pi * t * 1.63 + 0.41)
        y = 0.11 * env * a
        ir = rng.normal(size=(sr // 2, 2)) * np.exp(-np.arange(sr // 2)[:, None] / 4400)
        ir[:670] = 0
        ir *= 0.36 / np.linalg.norm(ir, axis=0)
        ir[0] = [0.99, 1.01]
        return signal.fftconvolve(y[:, None], ir, axes=0)[: len(t)].astype("f")

    q = np.arange(sr * 3) / sr
    high = pipe(np.array([1318, 1480, 1175])[(q // 1).astype(int)], q, False)
    t = np.arange(sr * 12) / sr
    notes = np.array([440, 392, 330, 392, 440, 494, 392, 370, 330, 494, 523, 494])
    low = pipe(notes[(t * 2).astype(int) % len(notes)], t, True)
    low *= np.clip(np.maximum(4 - t, t - 8) * 22, 0, 1)[:, None]
    # A held independent chord, moving strings and quiet cymbals continue
    # during the four-second rest; no score information is given to the model.
    chord = 0.016 * np.sin(2 * np.pi * t * 196) + 0.013 * np.sin(2 * np.pi * t * 294)
    arp = np.array([247, 261, 294, 330, 370, 294])[(t / 2).astype(int)]
    phase = np.cumsum(arp * (1 + 0.0025 * np.sin(2 * np.pi * t * 4.95))) * 2 * np.pi / sr
    other = 0.026 * sum(np.sin(phase * h) / h for h in range(1, 11))
    bright = signal.sosfilt(
        signal.butter(4, [4500, 12000], fs=sr, btype="bandpass", output="sos"), rng.normal(size=len(t))
    )
    bed = (
        chord[:, None] * [0.74, 1.12]
        + other[:, None] * [1.21, 0.83]
        + 0.011 * (bright * np.exp(-((t + 0.1) % 0.28) / 0.06))[:, None]
    )
    return high, low, bed.astype("f")


def metric(x, b, y, gate):
    def energy(x):
        return float((x * x).sum(dtype="d")) + 1e-15

    def db(x, y):
        return round(float(10 * np.log10(energy(x) / energy(y))), 2)

    rest = slice(round(4.35 * sr), round(7.65 * sr))
    active = np.r_[0 : 4 * sr, 8 * sr : 12 * sr]
    # Spectral error of the actual output against the known instrumental.
    # Both target leakage and missing backing contribute to this error.
    err = y - b

    def low(a):
        return signal.sosfilt(
            signal.butter(5, [300, 550], fs=sr, btype="bandpass", output="sos"), a, axis=0
        )

    diff = 10 * np.log10(np.mean(y.reshape(-1, 882, 2) ** 2, axis=(1, 2)) + 1.0e-12)
    truth = 10 * np.log10(np.mean(b.reshape(-1, 882, 2) ** 2, axis=(1, 2)) + 1.0e-12)
    return dict(
        bed_snr=db(b[active], err[active]),
        low_suppression=db(low(x)[active], low(err)[active]),
        rest_loss=round(energy(err[rest]) / energy(b[rest]), 6),
        gate_edges=int(np.sum(abs(np.diff((gate > 0.5) * 1)))),
        rms_error_95=round(float(np.percentile(abs(np.diff(diff - truth)), 95)), 2),
    )


def run():
    dev, name = device.gpu()
    dev = dev or device.CPU
    r, x, b = fixture()
    ref = roles.reference(r, "mix", False, check)
    obs = roles.scan(x + b, False, check, lambda *a: None)
    plan = roles.decide(obs, check, ref)
    solo, _ = roles.render(x + b, plan, 0, 1.0, check, dev, True)
    result = metric(x, b, x + b - solo, plan.gate)
    print(result, flush=True)
    device.release(dev)
    return result


if __name__ == "__main__":
    result = run()
    assert result["bed_snr"] > 4 and result["gate_edges"] <= 4
    assert result["low_suppression"] > 12 and result["rest_loss"] < 0.04
    assert result["rms_error_95"] < 1.4
    (REPORTS / "registers.json").write_text(json.dumps(result, indent=2), encoding="utf8")
