# 测试

在项目根目录运行。源码版安装见[环境说明](../docs/models.md)。便携版可将第一行的路径改为 `.\runtime\python\python.exe`。

~~~powershell
$python = ".\runtime\python\Scripts\python.exe"
& $python -B -m tests.downloads
& $python -B -m tests.clarity
& $python -B -m tests.phrasing
& $python -B -m tests.backend
& $python -B -m tests.neural
& $python -B -m tests.registers
& $python -B -m tests.transport
~~~

- 前三项无需权重，分别检查下载中断及摘要、伴奏高频恢复、木管急跳与合奏保护。`tests.downloads` 模拟网络响应。
- 后四项使用基础模型，覆盖取消与回退、预测融合、跨音区跟踪和本地 HTTP 上传、拖动、音色参考、原曲复用及同步旋律。HTTP 测试优先使用本机的额外测试素材，缺失时使用仓库内置示例。
- 若已准备全部 AI 权重和 CUDA 环境，再运行 `& $python -B -m tests.gpu`。该项用内置示例的前 10 秒验证真实模型推理及三轨音频导出。回退到 CPU 会使该项失败。
- 临时任务位于 `runtime/tmp/`，数值报告写入 `runtime/test-results/`。对比基线保存在 [baselines/](baselines/)。

## 额外研究测试

`changes`、`treble`、`roles`、`refinement`、`regression` 和 `role_examples` 使用未随源码附送的研究素材。VSCO 2 CE 原始采样放在 `runtime/notes/`，独奏用 LLVln ArcoVib 的 E4、A4、C5、E5、G5、C6，合奏用 VlnEns susVib 的 A2、D3、A3、C4。部分测试还需 QuartSet 的 `wav/2403-0.wav`，本机名为 `runtime/quart.wav`。出处见[素材说明](../THIRD_PARTY_NOTICES.md)。

`tests.violin` 的脚本入口会重新生成内置练习曲。仅在计划更新演示素材时运行，打包前须重新核对内容和摘要。
