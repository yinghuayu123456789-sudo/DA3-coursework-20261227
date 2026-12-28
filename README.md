# DA3 单目度量深度估计可靠性研究

本仓库是原课程实验的**公开精简版**。仅包含自编实验代码、公开数据集清单、依赖/版本、匿名统计结果及去除图像内容的公开报告，不含课程教师文件、自采原照片、第三方原始数据、模型权重、完整预测缓存或私人资料。

## 研究与结果

固定 Depth Anything 3 Metric-Large 的预训练权重，不重新训练基础网络。在 NYU Depth V2 的 644 张拟合图及 151 张场景互斥验证图上估计并选择校准参数，冻结后测试 NYU/iBims-1。全部指标为各图先计算、再等权平均的米制光轴深度误差。DASC 是预测距离条件的五节点分段线性倍率校准，并与固定全局比例、仿射对照。

| 评价数据 | 原始 DA3 MAE (m) | DASC MAE (m) |
|---|---:|---:|
| NYU 官方测试，654 张 | 0.202762 | 0.181098 |
| iBims-1，100 张 | 0.213807 | 0.255908 |
| 补充自采棋盘格，5 张 / 270 点（PnP 几何参考） | 0.299107 | 0.300704 |

NYU 降低 10.68%，相较全局比例只多降低 0.37 mm；iBims-1 反而增加 19.69%。这只是冻结校准方法的同域收益，不是通用模型提升。自采结果仅为几何参考，没有独立实测距离；不把该结果表述为已完成真实测距验证。

[公开研究报告（PDF）](docs/research_report_public_zh.pdf) · [关键结果](results/public_summary.csv) · [冻结校准参数](results/frozen_calibration.json) · [完整公开数据清单](config/public_rgbd_manifest.csv)

## 环境和第三方资源

原正式运行环境：Linux、Python 3.10.22、Tesla V100 16 GB、PyTorch 2.0.1+cu117、torchvision 0.15.2+cu117、CUDA runtime 11.7、xformers 0.0.20、OpenCV 4.11、NumPy 1.26.4，实际依赖快照见 `config/environment_versions_original.txt`。这是历史记录（包含宿主环境复用导致的重复版本），不建议直接当作 pip lock 安装。

- DA3 官方代码：[Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)，固定提交 `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`（Apache-2.0）。
- 米制权重：[DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE)。从官方取得 `config.json` 与 `model.safetensors`，置于 `models/da3metric/`，权重 SHA256 见 `config/source_sha256.txt`。
- [NYU Depth V2 官方站](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)：完整 `nyu_depth_v2_labeled.mat` 及作者提供的官方 `splits.mat`。
- [iBims-1 官方站](https://www.asg.ed.tum.de/lmf/ibims1/)：下载 core MATLAB 100 图版本并解压；论文 DOI [10.1016/j.cviu.2019.102877](https://doi.org/10.1016/j.cviu.2019.102877)。
- 数据与模型由各自提供方分发，使用者应遵守原始许可/引用要求。本仓库不再分发它们；不替第三方资源更改许可，不宣称本仓库自编脚本具有未经确认的开放许可。

### 环境搭建（Linux，CUDA 可用）

以下为按原版本配置的复现建议。源码版本和部分关键依赖锁定；不同 CUDA / OS 可能需要相容调整。新的环境安装及全量推理尚未在此公开副本重新运行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 \
  --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 third_party/Depth-Anything-3
git -C third_party/Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python -m pip install -r third_party/Depth-Anything-3/requirements.txt -c config/runtime_constraints.txt
python -m pip install -e third_party/Depth-Anything-3 --no-deps
```

### 数据准备

仅在你获取官方数据后执行，目标路径要求不存在，以免覆盖现有数据。NYU 使用原始对齐深度 `rawDepths`（不是插值填补的 `depths`），RGB 转 H×W×3；iBims 取 `data.rgb`、`data.depth`、`data.calib`，将 `mask_invalid` 或 `mask_transp` 为 0 的像素置为 NaN。上述规则已与历史准备数据的代表样本只读核对；尚未在公开副本全量重建。历史清单 SHA256 为 `91c491829823dfa29867fe3015a8f2cac8824e07e96b046cdc244e336b7c6ff1`。清单中的路径均为相对路径，不包含数据本体。

```bash
python scripts/prepare_public_data.py \
    --nyu-mat /path/to/nyu_depth_v2_labeled.mat \
    --nyu-splits /path/to/splits.mat \
    --ibims-mat-dir /path/to/ibims1_core_mat \
    --out data/public_rgbd
```

### 实验与分析

选择一张有权使用且空闲的 GPU。原项目使用物理 GPU1；公开版本允许选择其他一张 GPU。 `--out` 必须是一个新路径。不得重用或覆盖归档结果。

```bash
# 将 <GPU_ID> 换成你获准使用的单张 GPU 编号
export CUDA_VISIBLE_DEVICES=<GPU_ID>
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
# 检查权重 hash：sha256sum models/da3metric/model.safetensors
python scripts/reproduce_public.py --data data/public_rgbd --checkpoint models/da3metric \
    --out runs/smoke --smoke
python scripts/reproduce_public.py --data data/public_rgbd --checkpoint models/da3metric \
    --out runs/formal_public
```

`reproduce_public.py` 以原正式代码为基础仅改可配置数据/权重路径、单 GPU 运行保护、可选自采分支；校准数学、场景划分、验证选择与公开集指标保持不变。自采分支默认不运行，`--include-private-board` 仅适用于另行授权并已在本地提供对应原图和几何参考的情况。此公开仓库没有原图，不能完整复现那部分独立实验。

历史结果不应被覆盖：

```bash
# 从既有 CSV 重新计算配对统计和汇总图，不需要 GPU
python scripts/analyze_results.py --results results --out runs/archived_analysis
python -m unittest discover -s tests -v
```

`results/` 是原实际运行的归档结果，`protocol.json` 中的硬件编号和日期仅描述原运行。该历史协议的文字一处将 iBims 无效点写作“zero”；读回准备数组确认被两个掩码排除者实际置 NaN，评测掩码始终排除非有限或 [0.001,10] m 之外的参考值，因此不影响旧结果。公开版本的复现脚本已更正这条说明；历史表未被篡改。

## 目录

- `scripts/`：原方法的公开复现入口、公开数据转换器、CPU 统计脚本与自采几何参考算法（只含代码）。
- `config/`：官方数据清单、版本、来源散列、环境约束。
- `results/`：公开验证/测试逐图指标、距离/亮度分层、配对统计、冻结方案；自采只保留汇总结果。
- `figures/`：数值统计图，不发布任何原始/场景图像。
- `docs/`：公开净化报告。

研究结论受限于校准域、单目尺度不确定性与真实距离标注不足；自采棋盘格仅借助已知边长 24 mm 与 PnP 得到几何深度参考，并非卷尺/测距仪独立读数。请引用 DA3、NYU Depth V2、iBims-1 的原始论文与数据来源。详见报告。
