# 第三方项目、权重与素材

[弦外首页](README.md) · [版权范围](COPYRIGHT.md) · [BibTeX](REFERENCES.bib) · [下载及校验](docs/models.md)

本源码包包含本地推理实现、一个弦乐练习示例、应用预览图和所列许可文本。权重、原始采样、用户录音、第三方运行环境及其二进制文件不随包分发。代码、参数文件、权重和训练素材可能适用不同条款。

## 四个模型文件

| 模型与署名 | 在弦外的作用 | 许可与核验范围 |
| --- | --- | --- |
| [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) · Spotify AB，2022 | 使用 ICASSP 2022 版 [nmp.onnx](https://github.com/spotify/basic-pitch/tree/dfb20ef559dff1792e11e022f3f0c7008c1dee6d/basic_pitch/saved_models/icassp_2022) 推断音高。安装时改名为 `basic_pitch.onnx` | 上游项目采用 [Apache-2.0](licenses/Basic-Pitch-Apache-2.0.txt)。源码包不内嵌该模型 |
| [UVR-MDX-NET Inst HQ 3](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models) · Ultimate Vocal Remover / TRvlvr | 对伴奏进行估计，供人声分离和自动判断使用。GitHub 资产编号 112310332，参数参考 [MDX 模型数据](https://github.com/TRvlvr/application_data/blob/main/mdx_model_data/model_data.json) | [UVR 代码许可](https://github.com/Anjok07/ultimatevocalremovergui/blob/master/LICENSE) 明确排除模型。[模型目录](https://github.com/TRvlvr/application_data/blob/main/filelists/uvr6_model_catalog.json) 中本条目未给出独立权重许可，商用与再分发需另查 |
| [MVSep Mega 53 Stems v1](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) · Roman Solovyev / ZFTurbo，MVSep | [mega.py](app/neural/mega.py) 实现 BS-RoFormer 推理，参照该版配置和声部次序，本地选择部分输出头。下载后改名为 `mvsep_mega53.ckpt` | [MSST 代码许可 MIT](licenses/MSST-MIT.txt)。本次核对的模型发布页未明确给出权重独立商用和再分发许可 |
| [Banquet / query-bandit](https://github.com/kwatcharasupat/query-bandit) · Karn N. Watcharasupat、Alexander Lerch，2024 | [banquet.py](app/neural/banquet.py) 在实际应用中仅载入 PaSST 查询编码器，比较参考与候选音色。原始 `ev-pre-aug.ckpt` 仅改名为 `banquet_ev.ckpt`，内容未修改 | [代码 MIT](licenses/Banquet-MIT.txt)。[Zenodo 权重记录](https://doi.org/10.5281/zenodo.13694558) 登记为 **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** |

Banquet 权重的许可包括署名、非商业使用、改编后分享时采用相同或兼容许可等条件。分享时应按适用条款保留作者、作品名、来源和许可信息并说明修改。具体见 [许可全文](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode) 与 [Zenodo 元数据](https://zenodo.org/api/records/13694558)。只读取编码器不会自动取得额外许可。切勿将此权重标成 MIT，或把该条款扩展到项目全部源码。

四项文件名、URL、字节数和 SHA-256 见 [app/models.json](app/models.json)。其中 MVSep 的 SHA-256 与 [GitHub 发布资产元数据](https://api.github.com/repos/ZFTurbo/Music-Source-Separation-Training/releases/tags/v1.0.21) 一致，Banquet 文件另与 Zenodo 登记的 MD5 核对。摘要用于核对版本与完整性。

## 研究和实现参考

- Rachel M. Bittner 等，2022，[A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation](https://github.com/spotify/basic-pitch)，Basic Pitch 音高模型。
- [KUIELab / Woosung Choi 等，MDX-Net](https://github.com/kuielab/mdx-net)，人声和伴奏分离网络背景。该项目与本应用加载的 UVR 权重分别列示。
- Wei-Tsung Lu 等，[Music Source Separation with Band-Split RoPE Transformer](https://arxiv.org/abs/2309.02612)。实现参考 [Phil Wang 的 BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)，保留其 [MIT 文本](licenses/BS-RoFormer-MIT.txt)。
- Roman Solovyev 等，[Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)，[框架论文](https://arxiv.org/abs/2607.23395)。
- Karn N. Watcharasupat、Alexander Lerch，[A Stem-Agnostic Single-Decoder System for Music Source Separation Beyond Four Stems](https://arxiv.org/abs/2406.18747)，ISMIR 2024。
- Khaled Koutini 等，[Efficient Training of Audio Transformers with Patchout](https://arxiv.org/abs/2110.05069)，[PaSST 项目](https://github.com/kkoutini/PaSST) 与 [Apache-2.0 文本](licenses/PaSST-Apache-2.0.txt)。本应用不另行下载独立 PaSST 检查点。

## 演示与研究素材

- **随包提供**　[app/duet.wav](app/duet.wav) 是项目编排的 16 秒小提琴练习曲。使用 Versilian Studios 的 [VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE) 独奏和合奏小提琴采样，采样采用 [CC0 1.0](licenses/VSCO-2-CE-CC0.txt)。[生成脚本](tests/violin.py) 调整音高、包络和声像，添加反射并混音。[界面截图](docs/preview.png) 展示该示例。
- **仅本机研究**　Erika Rumbold、George Tzanetakis，2025，[QuartSet](https://doi.org/10.5281/zenodo.15708701)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。`wav/2403-0.wav` 来自数据集标注的 European Archive。测试截取片段、调整音量并叠加独奏。
- **仅本机研究**　Steven M Bryant，2013，*Slow Motion Dream (ft. CSoul, Alex Beroza & Robert Siekawitch)*，ccMixter，经 [Deezer Spleeter 测试样例](https://github.com/deezer/spleeter/blob/master/audio_example.mp3) 用于人声判断。该录音未附送，公开测试可使用内置练习曲。

## 第三方运行组件

| 组件 | 用途及许可来源 |
| --- | --- |
| [CPython](https://docs.python.org/3/license.html)、[NumPy](https://numpy.org/doc/stable/license.html)、[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) | 解释器、数组和信号处理。另有轮子内的数值库通知 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | 基础模型的 CPU 推理 |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg)、[FFmpeg](https://ffmpeg.org/legal.html) | 调用 FFmpeg 进程读取媒体。Python 包的许可不替代 FFmpeg 二进制的条款。本机测试构建报告启用 `--enable-gpl` 和 `--enable-version3`，另行分发需检查实际构建 |
| [SoundFile](https://github.com/bastibe/python-soundfile)、[libsndfile](https://github.com/libsndfile/libsndfile) | WAV 读写。Python 封装和底层音频库分别适用各自条款 |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[torchaudio](https://github.com/pytorch/audio/blob/main/LICENSE)、[CuPy](https://github.com/cupy/cupy/blob/main/LICENSE)、[NVIDIA CUDA](https://docs.nvidia.com/cuda/eula/index.html) | 可选 GPU 推理、重采样和频谱处理。驱动、运行库与数值库请按实际安装版本核对 |

安装项见[基础环境](requirements.txt)、[频谱加速](requirements-cuda.txt)、[AI 环境](requirements-ai.txt)。以上说明只针对源码发布，不能作为包含第三方二进制文件的安装包许可清单。
