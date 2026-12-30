# 模型与安装

[返回首页](../README.md) · [许可和署名](../THIRD_PARTY_NOTICES.md) · [机器可读清单](../app/models.json)

## 选择安装方式

使用 Windows x64 和 Python 3.12。在仓库根目录运行 PowerShell。首次安装需要联网，应用处理音视频时不主动下载模型。源码版和已配好的便携版请放在不同目录。

| 能力 | 需要的组件 | 适用情况 |
| --- | --- | --- |
| 器乐乐句跟踪 | Basic Pitch | 无独显也能用。强制选「器乐主旋律」或「独奏小提琴」并关闭 AI 可只装该权重 |
| 人声与智能识别 | UVR-MDX-NET Inst HQ 3 | 无参考的智能识别先抽样判断，再使用人声或器乐分支 |
| AI 音色分离 | 前两项加 MVSep Mega 53、Banquet、CUDA 版 PyTorch | 需要可用的 NVIDIA 显卡和兼容驱动。参考不明确时可能回退到乐句跟踪 |
| 频谱计算加速 | 可选 CuPy 和本机 CUDA 12.x 工具链 | 独立于 PyTorch 推理。不安装时仍可用 CPU 分析频谱 |

**请先检查使用条件。** Banquet 权重登记为 [CC BY-NC-SA 4.0](https://doi.org/10.5281/zenodo.13694558)。UVR 和 MVSep 的独立权重许可尚未确认。不要把下载成功视为商业授权。若仅需基础器乐处理，可只下载 Basic Pitch。

~~~powershell
py -3.12 -B -m tools.setup
py -3.12 -B -m tools.models --download --only pitch
~~~

常规基础版安装两个 ONNX 文件，约 67 MB。可在原有源码版环境上重复运行。

~~~powershell
py -3.12 -B -m tools.setup --download
~~~

可选 AI 增加约 2.01 GB 的权重，PyTorch 环境另占空间。独立环境配置见 [requirements-ai.txt](../requirements-ai.txt)，使用 [PyTorch 2.8.0 的 CUDA 12.6 构建](https://pytorch.org/get-started/previous-versions/)。[MVSep 原模型发布说明](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) 建议至少 16 GB 显存。弦外采用分批注意力和按需选取输出，本机测试显卡为 RTX 3090，未验证最低显存。

~~~powershell
py -3.12 -B -m tools.setup --ai --download
~~~

若本机已安装 CUDA 12.x 工具链且可加载 NVRTC，可另行运行 `py -3.12 -B -m tools.setup --cuda`。该参数仅安装 [CuPy 等依赖](../requirements-cuda.txt)，不会安装驱动。出现 CUDA 问题时，在当前 PowerShell 会话中运行 `$env:XIANWAI_DEVICE = "cpu"` 后重新启动。此设置同时关闭可选 AI。

## 手动安装与校验

在项目根目录创建 `models` 文件夹，从下表的上游地址下载，按第二列命名。仅重命名，勿转换格式。下载脚本仅获取缺失的文件，已存在但校验不符时会报错并保留原文件。

| 上游原文件 | 本机文件名 | 字节数 |
| --- | --- | ---: |
| [nmp.onnx](https://raw.githubusercontent.com/spotify/basic-pitch/dfb20ef559dff1792e11e022f3f0c7008c1dee6d/basic_pitch/saved_models/icassp_2022/nmp.onnx) | `basic_pitch.onnx` | 230444 |
| [UVR-MDX-NET-Inst_HQ_3.onnx](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx) | `UVR-MDX-NET-Inst_HQ_3.onnx` | 66759214 |
| [mvsep_mega_model_bs_roformer_53_stems_v1.ckpt](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems_v1.ckpt) | `mvsep_mega53.ckpt` | 1368919887 |
| [ev-pre-aug.ckpt](https://zenodo.org/records/13694558/files/ev-pre-aug.ckpt?download=1) | `banquet_ev.ckpt` | 645470187 |

~~~powershell
py -3.12 -B -m tools.models
py -3.12 -B -m tools.models --ai
~~~

第一条仅验证基础文件，第二条检查四个文件。只检查一个模型可用 `--only pitch`、`--only mdx`、`--only mega` 或 `--only banquet`。添加 `--download` 才会获取缺失文件。下载失败可从[来源与发布页](../THIRD_PARTY_NOTICES.md) 手动取得原文件。若上游更新导致摘要不符，请核对版本，无需关闭校验。

SHA-256 在 [app/models.json](../app/models.json) 中统一维护。基础模型和 GPU 模型加载时复用同一清单。MVSep 的结构参数已写入推理代码，无需另存 YAML。Banquet 加载原始检查点中的查询编码器。下载中间文件只在项目的 `models/` 写入，下载或校验失败时清理。

## 排错

- **找不到 py**　安装包含 Launcher 的 Python 3.12 x64，或用完整的 Python 3.12 解释器路径替代 `py -3.12`。安装后请从仓库根目录运行启动脚本。
- **没有出现窗口**　运行 `.\runtime\python\Scripts\python.exe -B main.py --server`，在本机浏览器打开终端打印的地址。不要对外共享该临时地址。便携环境的解释器位于 `runtime\python\python.exe`。
- **AI 未启用**　悬停查看结果区的原因。人声和同步旋律走独立路径。CUDA 不可用、权重不完整、参考匹配失败、磁盘空间不足时可能只运行基础分析。
- **安装路径变更**　源码版的虚拟环境依赖创建时的路径。更换位置请在新的源码副本重新安装环境。
