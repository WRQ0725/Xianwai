"""Check high jumps, orchestral hand-offs and identity on quiet inputs."""

import numpy as np

from app import ai, device, dsp, phrasing


def evaluate(dev):
    sr = dsp.SR
    t = np.arange(3 * sr + 75) / sr
    f = np.array([1175.0, 1820.0, 2130.0, 1520.0, 2250.0])[(t / 0.085).astype(int) % 5]
    p = np.cumsum(f) * 2 * np.pi / sr
    solo = (
        (0.16 * np.sin(p) + 0.027 * np.sin(3 * p))[:, None] * np.array([[1.0, 0.9]]) * (t[:, None] < 1.5)
    ).astype("f")
    bed = np.column_stack(
        [0.05 * np.sin(2 * np.pi * u * t) + 0.03 * np.sin(2 * np.pi * 335 * t) for u in (232.0, 476.0)]
    ).astype("f")
    x = bed + solo
    # First pass missed all jumps and followed the orchestra after the rest.
    wrong = bed * (0.88 * (t > 1.65))[:, None].astype("f")
    trust = np.where(t < 1.5, 0.81, 0.12).astype("f")
    prior = np.column_stack((solo * 0.035, trust, bed, solo * 0.84, bed))
    data = dict(heads={"woodwind": 1.0}, match=0.94, clarity=100)
    full = ai.fuse(x, wrong, prior, 1.0, data, dev)
    out = x - full
    err = out - bed
    a = slice(int(0.2 * sr), int(1.4 * sr))
    b = slice(int(1.8 * sr), int(2.9 * sr))
    assert np.std(err[a]) < 0.13 * np.std(solo[a]), np.std(err[a])
    assert np.std(err[b]) < 0.12 * np.std(bed[b]), np.std(err[b])
    assert np.allclose(ai.fuse(x, wrong, prior, 0.5, data, dev), full * 0.5, atol=1.0e-6)
    assert not ai.fuse(x, wrong, prior, 0, data, dev).any()
    quiet = np.zeros_like(x)
    assert not ai.fuse(quiet, quiet, prior * 0.0, 1.0, data, dev).any()

    def st(v):
        return device.transform(v, 2048, 512, dev)

    # A strong upper harmonic from the orchestra alone is not a solo.
    br = (bed + 0.125 * np.sin(2 * np.pi * 1830 * t[:, None])).astype("f")
    y = phrasing.reconcile(
        st(br),
        st(quiet),
        st(quiet),
        st(quiet),
        st(br),
        dev[0].ones((1 + len(t) // 512, 1), dtype="f"),
        dev,
    )
    assert np.max(abs(device.host(y))) < 1.0e-5
    return out


if __name__ == "__main__":
    base = evaluate(device.CPU)
    dev, _ = device.gpu()
    if dev:
        try:
            out = evaluate(dev)
            assert np.max(abs(out - base)) < 2.0e-4
        finally:
            device.release(dev)
    print("Jumps, orchestral continuity, high backing and silence OK", "CPU + CUDA" if dev else "CPU")
