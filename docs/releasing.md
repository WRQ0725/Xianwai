# 发布源码

本流程仅创建本地文件，不会建远程仓库、提交或推送。仓库名称、作者署名和原创部分许可证由权利人决定。

## 首次公开前

1. 核对 [版权声明](../COPYRIGHT.md)。当前以保留权利的源码展示方式准备。若计划允许他人复用或协作，先确认权属和授权范围，再添加选定许可证并同步首页、声明和文件清单。不要把模型或外部素材一并纳入项目许可证。
2. 复查[第三方声明](../THIRD_PARTY_NOTICES.md) 和[模型清单](../app/models.json)。特别关注 Banquet 权重的非商业、署名和相同方式共享条款，以及 UVR、MVSep 单独权重许可的确认情况。
3. 按[测试说明](../tests/README.md) 验证功能。检查截图、示例、配置和日志，确认不含个人信息、实际用户音视频或未获授权的曲目。
4. 仅考虑发布下面构建的源码目录。若将来希望提供含 Python、FFmpeg、CUDA、库或权重的一键安装包，需按实际二进制构建和发布方式另行复核许可、通知和对应源码义务。

## 本地构建

~~~powershell
py -3.12 -B -m tools.release --check
py -3.12 -B -m tools.release
~~~

得到 `dist/` 下的 ZIP 和同名 `.sha256`。ZIP 内是独立项目目录。解压到空目录，再从解压的目录创建仓库。请保留隐藏的 `.github/`、`.gitattributes` 和 `.gitignore`。如使用 GitHub Actions，仓库中的工作流仅运行 Windows CPU 检查，不上传构建或读取私人素材。

[清单](../tools/source-files.txt) 逐一列出所有发布文件。`.gitignore` 按它生成，默认忽略其他新增文件。增加文件时先审核内容与来源，更新清单，再运行 `py -3.12 -B -m tools.release --write-ignore --check`。演示音频和预览图还需核对 [打包器](../tools/release.py) 中的 SHA-256。该工具检查文件大小、路径、语法、文档内部链接、已知媒体摘要和部分敏感内容模式。仍需人工复核最终差异与仓库历史。

提交前可在解压的项目目录执行以下检查。只在新仓库中执行初始化。

~~~powershell
git init -b main
git add --dry-run .
git status --short
~~~

不应出现 `runtime/`、`models/`、`output/`、本机研究文档、独立测试录音或环境配置。忽略规则不会从已有 Git 历史中删除文件。
