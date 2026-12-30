# 弦外 · Xianwai

**从音视频中提取伴奏，按乐句和参考音色跟踪主奏。** 面向 Windows 的本地伴奏提取工具，适合器乐练习、排练试听和分轨研究。

[快速开始](#快速开始) · [模型与安装](docs/models.md) · [测试](tests/README.md) · [第三方声明](THIRD_PARTY_NOTICES.md) · [版权](COPYRIGHT.md)

![弦外 1.8 在 Windows 上处理内置弦乐练习曲，显示伴奏波形和主旋律音高](docs/preview.png)

## 能做什么

独奏小提琴和伴奏弦乐可能使用同一种乐器。弦外会比较旋律走向、休止、音色和声像，估计谁在领奏。遇到齐奏，可以指定一段独奏作为参考，或者给出与原曲对齐的旋律录音。

| 录音情况 | 建议操作 |
| --- | --- |
| 歌曲或不确定主声部 | 先用「智能识别」。人声模式可能同时移除和声 |
| 笛子、吉他或小提琴独奏 | 选「器乐主旋律」，从本曲取一段清晰独奏，或上传参考音色 |
| 同音色的两个声部轮流领奏 | 上传同步旋律，保留休止处的静音。乐队单独接奏的区间可标记「保留原声」 |
| 笛声急跳、大合奏 | 可选 GPU 分析在匹配木管后自动降调复查高音，并估计其他声部以保护合奏力度 |

**当前为 1.8 研究版。** 同音齐奏、强混响、录音中的极弱声部和快速换音仍可能出现残留或误删。建议先处理有代表性的 20 秒，切换到「主声部」听听乐队有没有被一起抽走。

## 快速开始

需要 Windows x64、64 位 [Python 3.12](https://www.python.org/downloads/windows/)（含 Python Launcher、venv 和 pip）及 Edge 或 Chrome。基础版可用 CPU。源码包不含 Python 环境、FFmpeg 二进制或模型权重。

1. 解压仓库，在包含 `main.py` 的目录打开 PowerShell。先阅读[模型的使用条件](docs/models.md)。
2. 运行以下命令安装项目内的基础环境，从上游获取两个 ONNX 文件并校验。首次安装需要联网。

~~~powershell
py -3.12 -B -m tools.setup --download
.\启动弦外.cmd
~~~

3. 点击「使用弦乐示例」或拖入本地音频、视频。视频取第一条音频流。点击「开始提取」或「提取示例伴奏」。
4. 用 **1 / 2 / 3** 切换原曲、伴奏和主声部。空格播放或暂停，左右方向键跳转五秒。修改设置后需重新提取。

已经有本机便携环境时，可直接双击启动脚本。单独安装模型、启用 CUDA 或处理下载异常请看[安装指南](docs/models.md)。

> 可选 AI 使用的 [Banquet 权重](https://doi.org/10.5281/zenodo.13694558) 采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，包含非商业限制。UVR 和 MVSep 权重的单独再分发许可仍需确认。源码公开展示，原创部分尚未指定开源许可证。

## 输出与隐私

- 每次处理在 `output/` 生成单独目录，含 `原曲.wav`、`伴奏.wav`、`主声部.wav` 和 `分析.json`。三轨为 44.1 kHz、24 位双声道 PCM，每分钟合计约 48 MB。原曲轨是重采样后的对照，输入文件保持不变。
- 音频处理在本机完成，界面通过 `127.0.0.1` 与本地服务通信。模型下载由安装命令显式触发。安装完成后可离线提取。
- 项目运行环境、缓存、专用浏览器设置和临时文件在 `runtime/`。任务结束会清理工作副本，异常退出可能留下临时文件。`分析.json` 可能包含输入文件名，反馈问题前请检查隐私信息。

## 开发与引用

| 路径 | 内容 |
| --- | --- |
| [main.py](main.py) 和 [app/](app/) | 本地服务、界面、音高与乐句分析、频谱处理和导出 |
| [app/neural/](app/neural/) | 独立运行的 MVSep Mega 53 与 Banquet 查询编码器推理 |
| [app/models.json](app/models.json) | 模型文件名、上游地址、大小和 SHA-256 |
| [tools/](tools/) 和 [tests/](tests/) | 环境安装、模型校验、源码打包与回归测试 |

器乐分析使用 [Spotify Basic Pitch](https://github.com/spotify/basic-pitch)，人声与自动识别使用 [UVR-MDX-NET](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models)。可选 AI 结合 [MVSep Mega 53](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) 和 [Banquet](https://github.com/kwatcharasupat/query-bandit) 的 PaSST 编码器。内置练习曲使用 [VSCO 2 CE](https://github.com/sgossner/VSCO-2-CE) 采样。

参阅[作者和许可](THIRD_PARTY_NOTICES.md)、[论文与模型引用 BibTeX](REFERENCES.bib)、[发布检查](docs/releasing.md)。
