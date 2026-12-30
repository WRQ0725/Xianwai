"""Audio-conditioned separation for the Banquet ev-pre-aug checkpoint.
PaSST-OpenMIC, bidirectional TF-GRUs and FiLM. All inputs stay local.
"""

import math

import torch
from torch.nn import functional as F
from torchaudio.compliance.kaldi import get_mel_banks

from app.weights import DIRECTORY, MODELS


class Banquet:
    def __init__(self, device="cuda", encoder_only=False):
        self.device = device
        ck = torch.load(
            DIRECTORY / MODELS["banquet"]["filename"], map_location="cpu", weights_only=True, mmap=True
        )
        prefix = "model.query_encoder." if encoder_only else "model."
        self.w = {k[6:]: v.to(device) for k, v in ck["state_dict"].items() if k.startswith(prefix)}
        self.mel = F.pad(
            get_mel_banks(128, 1024, 32000, 0.0, 15000.0, 100.0, -500.0, 1.0)[0], (0, 1)
        ).to(device)
        if encoder_only:
            return
        self.rnns = []
        for j in range(16):
            net = torch.nn.GRU(128, 256, batch_first=True, bidirectional=True)
            key = f"tf_model.seqband.{j}.rnn."
            net.load_state_dict({k[len(key) :]: v for k, v in self.w.items() if k.startswith(key)})
            self.rnns.append(net.to(device).eval())
        self.bands = []
        for i in range(64):
            width = len(self.w[f"mask_estim.freq_weights/{i}"])
            left = math.floor(2 ** (10 * (i / 63 - 1 / 64)))
            self.bands.append((left, left + width))
        assert self.bands[-1][1] == 1025
        self.win = self.w["stft.window"]

    def fc(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def norm(self, x, name, eps=1.0e-5):
        return F.layer_norm(x, (x.shape[-1],), self.w[name + ".weight"], self.w[name + ".bias"], eps)

    @torch.inference_mode()
    def query(self, reference):
        r = reference.mean(1)[:441000]
        r = F.conv1d(F.pad(r[None, None], (9, 450)), self.w["query_encoder.resample.kernel"], stride=441)
        r = r.transpose(1, 2).flatten()[: math.ceil(len(reference[:441000]) * 320 / 441)]
        p = r[1:] - 0.97 * r[:-1]
        window = torch.hann_window(800, periodic=False, device=self.device)
        s = torch.stft(p, 1024, 320, 800, window, return_complex=True).abs().square()
        mel = (torch.log(self.mel @ s[:, :998] + 1.0e-5) + 4.5) * 0.2
        name = "query_encoder.passt.net."

        def param(k):
            return self.w[name + k]

        x = F.conv2d(
            mel[None, None], param("patch_embed.proj.weight"), param("patch_embed.proj.bias"), stride=10
        )
        x = x + param("freq_new_pos_embed") + param("time_new_pos_embed")[..., : x.shape[-1]]
        prefix = torch.cat([param("cls_token"), param("dist_token")], 1) + param("new_pos_embed")
        x = torch.cat((prefix, x.flatten(2).transpose(1, 2)), dim=1)
        for i in range(12):
            key = f"{name}blocks.{i}."
            z = self.norm(x, key + "norm1", 1.0e-6)
            q, k, v = self.fc(z, key + "attn.qkv").view(1, -1, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
            att = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2)
            x = x + self.fc(att, key + "attn.proj")
            z = self.norm(x, key + "norm2", 1.0e-6)
            x = x + self.fc(F.gelu(self.fc(z, key + "mlp.fc1")), key + "mlp.fc2")
        return self.norm(x[:, :2], name + "norm", 1.0e-6).mean(1)

    def encode(self, audio):
        s = torch.stft(audio.T, 2048, 512, window=self.win, return_complex=True) / self.win.norm()
        x = torch.view_as_real(s).permute(2, 0, 3, 1)
        rows = []
        for i, (a, b) in enumerate(self.bands):
            name = f"band_split.norm_fc_modules.{i}."
            rows.append(self.fc(self.norm(x[..., a:b].flatten(1), name + "norm"), name + "fc"))
        z = torch.stack(rows)
        for j, rnn in enumerate(self.rnns):
            name = f"tf_model.seqband.{j}."
            v = rnn(self.norm(z, name + "norm").contiguous())[0]
            z = (z + self.fc(v, name + "fc")).transpose(0, 1)
        return z, s

    def decode(self, z, s, query, length):
        def film(key):
            return self.fc(F.elu(self.fc(query, "film." + key + ".0")), "film." + key + ".2")

        grouped = F.group_norm(
            z.permute(2, 0, 1)[None], 8, self.w["film.gn.weight"], self.w["film.gn.bias"]
        )
        q = grouped[0].permute(1, 2, 0) * film("gamma") + film("beta")
        mask = torch.zeros_like(s)
        for i, (a, b) in enumerate(self.bands):
            name = f"mask_estim.norm_mlp.{i}."
            h = self.fc(self.norm(q[i], name + "norm"), name + "hidden.0").tanh()
            y = F.glu(self.fc(h, name + "output.0"))
            y = torch.view_as_complex(y.contiguous().reshape(-1, 2, b - a, 2)).permute(1, 2, 0)
            mask[:, a:b] += y * self.w[f"mask_estim.freq_weights/{i}"][:, None]
        return torch.istft(
            mask * s * self.win.norm(), 2048, 512, window=self.win, length=length
        ).T.contiguous()
