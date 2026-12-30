"""CPU checks for the hybrid stage. No neural network predictions are assumed perfect."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from app import ai, device, dsp, engine

SR = dsp.SR


def run():
    t = np.arange(SR * 4 + 573) / SR
    f = np.where(t < 1, 390.0, np.where(t < 2, 2280.0, np.where(t < 3, 3100.0, 535.0)))
    phase = 2 * np.pi * np.cumsum(f) / SR
    solo = (0.15 * np.sin(phase) + 0.04 * np.sin(phase * 3) + 0.03 * np.sin(phase * 5))[
        :, None
    ] * np.array([[1.0, 0.86]])
    bed = 0.09 * np.stack([np.sin(t * 321 * 2 * np.pi), np.cos(t * 605 * 2 * np.pi)], axis=1)
    x = (solo + bed).astype("f")
    # Contour detector missed every high note. Simulate some bleed and
    # level error in the audio-domain prediction.
    first = (solo * (f < 1500)[:, None]).astype("f")
    prior = np.column_stack([0.86 * solo + 0.075 * bed, np.ones(len(t))]).astype("f")
    info = dict(heads={"woodwind": 1.0}, match=0.9)

    def fuse(s):
        return ai.fuse(x, first, prior, s, info, device.CPU)

    out = fuse(1.0)
    assert np.allclose(fuse(0.5), out * 0.5)
    assert not fuse(0).any()
    for part in [
        slice(4000, SR - 4000),
        slice(SR + 4000, 2 * SR - 4000),
        slice(2 * SR + 4000, 3 * SR - 4000),
    ]:
        delta = (x - out - bed)[part]
        snr = 20 * np.log10(np.std(bed[part]) / np.std(delta))
        assert snr > 20, snr
    # Global and streaming envelope repair must match even at chunk edges.
    original = np.column_stack((x - out, out))
    restored = original.copy()
    gain = ai.stabilize(x, original[:, :2])
    ai.smooth_track(x, restored, lambda: None)
    assert abs(restored[:, :2] - original[:, :2] * gain).max() < 1.0e-6
    assert abs(restored[:, :2] + restored[:, 2:] - x).max() < 1.0e-6
    ai.smooth_track(x, original, lambda: None, [(0.0, 5.0)])
    assert np.array_equal(original[:, 2:], out)
    prior[:, 2] = 0.0
    assert abs(fuse(1.0) - first).max() < 1.0e-6
    # Test complementarity at a non-integer last hop and at both boundaries.
    step = 448 * 512
    w = np.sin(np.pi * (np.arange(2 * step) + 0.5) / (2 * step)).astype("f") ** 2
    total = np.zeros(step * 3 + 510, dtype="f")
    for i in range(-step, len(total), step):
        a, b = max(0, i), min(len(total), i + step * 2)
        total[a:b] += w[a - i : b - i]
    assert np.max(abs(total - 1.0)) < 2.0e-7
    with TemporaryDirectory(dir=dsp.ROOT / "runtime/tmp") as tmp:
        folder = Path(tmp)
        options = dict(mode="melody", start=0, seconds=2, noise=0, strength=100, neural=True)
        with (
            patch.dict(os.environ, XIANWAI_DEVICE="cpu"),
            patch.object(device, "gpu", return_value=(None, "CPU")),
        ):
            dest, r = engine.process(
                dsp.ROOT / "app/duet.wav",
                folder,
                "test.wav",
                "12345678",
                options,
                lambda *a: None,
                lambda: None,
                folder,
            )
            assert r["neural"]["enabled"] is False and r["neural"]["reason"]
            mix, back, removed = [sf.read(dest / (name + ".wav"))[0] for name in engine.STEMS]
            assert np.max(abs(mix - back - removed)) < 5.0e-7
    print("Hybrid fusion, high pitches, overlap, strength and CPU fallback OK")


if __name__ == "__main__":
    run()
