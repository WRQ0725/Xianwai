"""Local GPU worker for reference-conditioned orchestral separation."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from app.neural.banquet import Banquet
from app.neural.mega import STEMS, Mega
from app.neural.support import background_heads, backing
from app.weights import verify

SR = 44100
STEP = 448 * 512


def verify_weights():
    for key in ("mega", "banquet"):
        verify(key)


def calibrate(ref, net, encoder):
    # Candidate decoders can overlap almost completely. Never sum raw stems.
    ref = torch.from_numpy(ref).cuda()
    if len(ref) < 3 * SR:
        ref = ref.repeat(((3 * SR + len(ref) - 1) // len(ref), 1))
    if not torch.isfinite(ref).all() or ref.square().mean().item() < 1.0e-10:
        raise ValueError("参考段无有效信号")
    query = encoder.query(ref)
    den = ref.square().sum()
    scores = []
    preds = {}
    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        z, s = net.encode(ref)
        for i in range(len(STEMS)):
            y = net.decode(z, s, i, len(ref))
            net.groups.pop(i)
            projection = (ref * y).sum() / den
            explained = 1 - (ref - y).square().sum() / den
            scores.append((float(0.55 * explained + 0.45 * projection), i))
            preds[i] = y.cpu()
            if i % 10 == 0:
                print("head", i, torch.cuda.max_memory_reserved() // 1048576, flush=True)
    top = []
    for score, i in sorted(scores, reverse=True)[:6]:
        if score < 0.10:
            continue
        sim = F.cosine_similarity(query, encoder.query(preds[i].cuda())).item()
        top.append((score * (0.55 + 0.45 * max(0.0, sim)), i))
    top.sort(reverse=True)
    if not top or top[0][0] < 0.20:
        raise ValueError("参考音色未能匹配候选声部")
    selected = [(s, i) for s, i in top[:3] if s >= 0.80 * top[0][0]]
    ids = [i for _, i in selected]
    # Retain only selected heads for the entire track.
    net.groups.clear()
    weights = np.array([s**3 for s, _ in selected])
    weights /= weights.sum()
    return query, dict(zip(ids, weights.tolist())), float(top[0][0])


def register_heads(weights):
    # Broad wind predictions also include brass sections. Use narrower heads
    # for the pitch-shifted check, restricted to wind-like references.
    names = {STEMS[i] for i in weights}
    if not names.intersection({"woodwind", "flute", "oboe", "clarinet", "bassoon"}):
        return []
    narrow = [
        i
        for i in weights
        if STEMS[i] in {"woodwind", "flute", "oboe", "clarinet", "harmonica", "bassoon"}
    ]
    if STEMS.index("woodwind") not in narrow:
        narrow.append(STEMS.index("woodwind"))
    return narrow


def lower_query(x, net, ids):
    # The resampled waveform is evidence only. Neither resampling nor an
    # independently generated signal is applied to the original mix.
    from torchaudio.functional import resample

    slower = resample(x.T, 7, 10).T.contiguous()
    answers = net.infer(slower, ids)
    mean = sum(answers.values()) / len(ids)
    return resample(mean.T, 10, 7).T[: len(x)].contiguous()


@torch.inference_mode()
def run(folder, detail=False):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 无法使用 CUDA")
    torch.set_num_threads(4)
    verify_weights()
    print("start", torch.cuda.mem_get_info(), flush=True)
    net = Mega()
    encoder = Banquet(encoder_only=True)
    print("ready", torch.cuda.memory_allocated() // 1048576, flush=True)
    ref = np.fromfile(folder / "reference.raw", dtype="f", count=2 * 10 * SR).reshape(-1, 2)
    query, weights, score = calibrate(ref, net, encoder)
    print("selected", weights, flush=True)
    del ref
    torch.cuda.empty_cache()
    mix = np.memmap(folder / "mix.raw", dtype="f", mode="r").reshape(-1, 2)
    n = len(mix)
    narrow = register_heads(weights)
    bg = background_heads(weights) if detail or narrow else []
    competing = list(bg)
    if narrow and STEMS.index("brass") not in weights:
        competing.append(STEMS.index("brass"))
    ids = list(dict.fromkeys([*weights, *competing]))
    acc = np.memmap(
        folder / "prior.raw", dtype="f", mode="w+", shape=(n, 9 if narrow else 5 if bg else 3)
    )
    # Half-period complementary sin² windows. Two predictions at every sample,
    # including the first and last. Reflect only at actual recording boundaries.
    starts = range(-STEP, n, STEP)
    axis = np.arange(2 * STEP)
    fade = np.sin(np.pi * (axis + 0.5) / (2 * STEP)).astype("f") ** 2
    similarities = []
    for j, start in enumerate(starts):
        ix = (start + axis) % (2 * n - 2)
        x = torch.from_numpy(mix[np.minimum(ix, 2 * n - 2 - ix)]).cuda()
        preds = net.infer(x, ids)
        if j == 0:
            print("peak", torch.cuda.max_memory_reserved() // 1048576, flush=True)
        y = sum(preds[i] * w for i, w in weights.items())
        if not torch.isfinite(y).all():
            raise ArithmeticError("AI 输出无效")
        mid = y[STEP - 5 * SR : STEP + 5 * SR]
        sim = float(F.cosine_similarity(query, encoder.query(mid)).item())
        if not np.isfinite(sim):
            raise ArithmeticError("音色识别输出无效")
        similarities.append(round(sim, 4))
        valid = slice(max(0, start), min(n, start + 2 * STEP))
        seg = slice(valid.start - start, valid.stop - start)
        # Normalize the transition in similarity before continuous interpolation.
        trust = np.clip((sim - 0.33) / 0.26, 0.0, 1.0)
        acc[valid, :2] += y[seg].cpu().numpy() * fade[seg, None]
        acc[valid, 2] += trust * fade[seg]
        if bg:
            evidence = backing(x - y, preds, bg, net.win)
            if not torch.isfinite(evidence).all():
                raise ArithmeticError("伴奏估计无效")
            acc[valid, 3:5] += evidence[seg].cpu().numpy() * fade[seg, None]
        if narrow:
            rival = backing(x, preds, competing, net.win)
            shifted = lower_query(x, net, narrow)
            if not torch.isfinite(shifted).all() or not torch.isfinite(rival).all():
                raise ArithmeticError("跨音区复查输出无效")
            acc[valid, 5:7] += shifted[seg].cpu().numpy() * fade[seg, None]
            acc[valid, 7:9] += rival[seg].cpu().numpy() * fade[seg, None]
        print(j + 1, len(starts), flush=True)
    acc.flush()
    return dict(
        enabled=True,
        separator="MVSep Mega 53",
        encoder="Banquet PaSST",
        heads={STEMS[i]: round(w, 5) for i, w in weights.items()},
        match=round(score, 4),
        step=STEP,
        similarity=similarities,
        backingHeads=[STEMS[i] for i in bg],
        registerHeads=[STEMS[i] for i in narrow],
        registerScale=0.70 if narrow else None,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = run(folder, "--detail" in sys.argv[2:])
    (folder / "neural.json").write_text(json.dumps(result), encoding="utf8")
