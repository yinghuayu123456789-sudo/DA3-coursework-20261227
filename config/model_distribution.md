# DA3Metric-Large 官方模型权重与许可

本项目冻结使用官方 DA3METRIC-LARGE，未重训练、改写或重新打包内部权重。

- 官方模型卡（Apache-2.0）：https://huggingface.co/depth-anything/DA3METRIC-LARGE/blob/4010e39f3634a45bc60553321fb49fb760bd594e/README.md
- 固定 Hugging Face revision：4010e39f3634a45bc60553321fb49fb760bd594e
- 官方权重直链：https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/4010e39f3634a45bc60553321fb49fb760bd594e/model.safetensors
- 官方权重原始尺寸：1,336,734,448 bytes；SHA256: bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776 （官方文件页报告同一SHA）。
- 模型配置：[本项目归档 config](DA3METRIC-LARGE.config.json)；[官方 config](https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/4010e39f3634a45bc60553321fb49fb760bd594e/config.json)。
- 官方代码：https://github.com/ByteDance-Seed/Depth-Anything-3 ，固定commit 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4；[原Apache 2.0许可文本](../licenses/Depth-Anything-3.apache-2.0.txt)。
- 引用 Lin H et al., Depth Anything 3: Recovering the Visual Space from Any Views, ICLR 2026；原模型权重和代码由 ByteDance Seed Team / Depth Anything 作者提供。
- GitHub单文件Git限制使权重不进入Git历史；如本仓库Release可用，另见 [Releases](https://github.com/yinghuayu123456789-sudo/DA3-coursework-20261227/releases)。官方固定下载始终可用，无需Git LFS。

Linux 示例：

```bash
mkdir -p models/da3metric
curl -L -f --retry 3 -o models/da3metric/model.safetensors \
  https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/4010e39f3634a45bc60553321fb49fb760bd594e/model.safetensors
cp config/DA3METRIC-LARGE.config.json models/da3metric/config.json
echo 'bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776  models/da3metric/model.safetensors' | sha256sum -c -
```

注意：仅重放归档的公开/真实场景数值结果时，不必下载模型。
