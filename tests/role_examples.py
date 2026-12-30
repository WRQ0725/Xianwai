"""Export the small, deterministic comparison clips used in the guide."""

import numpy as np
import soundfile as sf

from app.dsp import ROOT
from tests.roles import SR, guide_wave, tests


def export():
    dest = ROOT / "tests/examples"
    dest.mkdir(exist_ok=True)
    source = tests()
    _, a, b, _, _ = next(source)
    _, c, d, _, _ = next(source)
    scale = min(1.0, 0.92 / max(np.max(abs(x)) for x in (a + b, c + d, d)))
    for name, data in [
        ("合奏", (a + b) * scale),
        ("合奏单声道", (c + d) * scale),
        ("同步旋律", guide_wave()),
        ("应保留的单声道伴奏", d * scale),
    ]:
        path = dest / (name + ".wav")
        sf.write(path, data, SR, subtype="PCM_24")
        assert sf.info(path).frames == 16 * SR


if __name__ == "__main__":
    export()
