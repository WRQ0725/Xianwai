"""Inference-only tensor operations for ZFTurbo's MVSep Mega 53 v1 weights.
Single encoder invocation, selective decoders. Stereo 44.1 kHz throughout.
"""

import math

import torch
from torch.nn import functional as F

from app.weights import DIRECTORY, MODELS

STEMS = (
    "accordion acoustic-guitar back-vocal banjo bass bassoon bells bowed_strings brass cello clarinet "
    "congas digital-piano dobro double-bass drums electric-guitar flute french-horn glockenspiel "
    "guitar harmonica harp harpsichord hh keys kick lead-vocal mandolin marimba oboe organ "
    "percussion piano saxophone sitar snare strings synth tambourine timpani toms triangle trombone "
    "trumpet tuba ukulele viola violin vocal wind wind-chimes woodwind"
).split()
GROUPS = [(24, 8), (12, 16), (8, 48), (8, 96), (8, 192), (1, 512), (1, 516)]


def norm(x, w):
    return F.normalize(x.float(), dim=-1) * math.sqrt(x.shape[-1]) * w


def rotate(t, angle):
    even, odd = t[..., ::2], t[..., 1::2]
    c, s = angle
    return torch.stack((even * c - odd * s, odd * c + even * s), -1).flatten(-2)


class Mega:
    def __init__(self, device="cuda"):
        self.device = device
        src = DIRECTORY / MODELS["mega"]["filename"]
        self.raw = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
        self.w = {k: v.to(device) for k, v in self.raw.items() if not k.startswith("mask_estimators.")}
        self.groups = {}
        self.win = torch.hann_window(2048, device=device)
        self.inputs = []
        n = 0
        for count, width in GROUPS:

            def stack(key):
                return torch.stack(
                    [self.w[f"band_split.to_features.{j}." + key] for j in range(n, n + count)]
                )

            self.inputs.append(
                (
                    stack("0.gamma")[:, None],
                    stack("1.weight").transpose(1, 2).contiguous(),
                    stack("1.bias")[:, None],
                )
            )
            n += count

    def head(self, id):
        if id not in self.groups:
            parts = []
            n = 0
            for count, width in GROUPS:

                def stack(key):
                    weights = [
                        self.raw[f"mask_estimators.{id}.to_freqs.{j}.0." + key]
                        for j in range(n, n + count)
                    ]
                    return torch.stack(weights).to(self.device)

                parts.append(
                    (
                        stack("0.weight").transpose(1, 2).contiguous(),
                        stack("0.bias")[:, None],
                        stack("2.weight").transpose(1, 2).contiguous(),
                        stack("2.bias")[:, None],
                    )
                )
                n += count
            self.groups[id] = parts
        return self.groups[id]

    def block(self, x, key):
        # Each row is independent. Split only the batch dimension, never
        # the sequence inside attention. This keeps full time/frequency context.
        batch = max(1, 16384 // x.shape[1])
        if len(x) > batch:
            out = torch.empty_like(x)
            for index in range(0, len(x), batch):
                out[index : index + batch] = self._attention(x[index : index + batch], key)
            return out
        return self._attention(x, key)

    def _attention(self, x, key):
        w = self.w
        length = x.shape[1]
        a = key + "0."
        z = norm(x, w[a + "norm.gamma"])
        q, k, v = (
            F.linear(z, w[a + "to_qkv.weight"])
            .reshape(len(x), length, 3, 8, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        phi = (
            torch.arange(length, device=x.device, dtype=torch.float32)[:, None]
            * w[a + "rotary_embed.freqs"]
        )
        angle = (phi.cos().to(q.dtype), phi.sin().to(q.dtype))
        att = F.scaled_dot_product_attention(rotate(q, angle), rotate(k, angle), v)
        gate = F.linear(z, w[a + "to_gates.weight"], w[a + "to_gates.bias"]).sigmoid()
        gated = (att.transpose(1, 2) * gate[..., None]).flatten(-2)
        x = x + F.linear(gated, w[a + "to_out.0.weight"])
        f = key + "1.net."
        z = norm(x, w[f + "0.gamma"])
        z = F.gelu(F.linear(z, w[f + "1.weight"], w[f + "1.bias"]))
        return x + F.linear(z, w[f + "4.weight"], w[f + "4.bias"])

    def encode(self, audio):
        s = torch.stft(audio.T, 2048, 512, window=self.win, return_complex=True)
        t = s.shape[-1]
        rows = torch.view_as_real(s).permute(2, 1, 0, 3).reshape(t, -1)
        pieces = []
        start = 0
        for (count, width), (gamma, w, b) in zip(GROUPS, self.inputs):
            end = start + count * width
            block = rows[:, start:end].reshape(t, count, width).transpose(0, 1)
            pieces.append(torch.baddbmm(b, norm(block, gamma), w))
            start = end
        z = torch.cat(pieces).float()
        for i in range(12):
            z = self.block(z, f"layers.{i}.0.layers.0.")
            z = (
                self.block(z.transpose(0, 1).contiguous(), f"layers.{i}.1.layers.0.")
                .transpose(0, 1)
                .contiguous()
            )
        return norm(z, self.w["final_norm.gamma"]), s

    def decode(self, z, s, id, n):
        parts = []
        start = 0
        for (count, width), (w1, b1, w2, b2) in zip(GROUPS, self.head(id)):
            a = torch.baddbmm(b1, z[start : start + count], w1).tanh()
            m = F.glu(torch.baddbmm(b2, a, w2), dim=-1)
            parts.append(m.transpose(0, 1).reshape(m.shape[1], -1))
            start += count
        mask = torch.cat(parts, dim=-1).float().reshape(-1, 1025, 2, 2)
        out = torch.view_as_complex(mask).permute(2, 1, 0) * s
        out[:, 0] = 0
        return torch.istft(out, 2048, 512, window=self.win, length=n).T.contiguous()

    @torch.inference_mode()
    def infer(self, audio, ids, mixed=True):
        with torch.autocast("cuda", dtype=torch.float16, enabled=mixed and self.device == "cuda"):
            z, s = self.encode(audio)
            return {i: self.decode(z, s, i, len(audio)) for i in ids}
