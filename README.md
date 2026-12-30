# DA3 单目度量深度估计可靠性：共享基座与条件尺度校准

本仓库公开原课程实验的自编复现代码、数据集清单、冻结校准、最新数值结果、经隐私审核的24张实拍RGB副本及其原预测缓存。公开基准的第三方原始图像/GT和私人课程文件仍不随库分发；DA3权重单独下载或使用Release，不写入Git历史。旧几何参考测试的专属脚本、成绩和旧版报告已从当前公开目录移除。

## 研究与主要结论

固定 Depth Anything 3 Metric-Large 预训练权重与单目RGB输入，不重训主干。依据推理时是否已知目标物体的物理尺寸采用两个尺度策略：
- **尺寸未知：**DASC 是预测距离条件的五节点分段线性倍率校准，从 NYU Depth V2 合法训练图拟合，按场景互斥验证集选择，冻结后评价同域/跨域；实拍24图不参与任何拟合或选型。
- **尺寸已知：**用单图可见矩形实际宽20 mm、高100 mm和近似相机K/D，通过预锁RGB角点与几何质量门计算轴向深度锚点，再统一缩放原DA3。尺寸是额外物理先验，不是纯RGB模型增强。几何门未通过则该分支不输出可靠几何尺度。

### 1. 公开数据/尺寸未知

| 数据 | DA3 MAE(m) ↓ | DASC MAE(m) ↓ | 说明 |
|---|---:|---:|---|
| NYU 官方654测试图 | 0.202762 | 0.181098 | MAE降低10.68%，δ1略降 |
| iBims-1 官方100图 | 0.213807 | 0.255908 | 跨域MAE增加19.69% |
| 真实场景24图（全图集的木块ROI） | 0.481146 | 0.497938 | 全部24高估，δ1均0 |

NYU的795开发图划分为644拟合/151场景互斥验证。DASC相较固定全局比例只多降低0.372 mm，按215测试场景重抽样20,000次的95%配对区间[−2.71,+1.94]mm跨零；相较原DA3配对差−21.664mm，区间[−30.02,−12.95]mm。不能宣称五节点独立收益稳定或跨域增强。

### 2. 真实场景/已知尺寸几何锚点

24图来自同一室内场景8档名义后表面距离，每档3张。近似参考深度为名义直尺后表面距离减木块厚18 mm；近似相机内参来自上一标定会话（同设备横图坐标换算），非精密整图GT。固定木块内部ROI，以每图ROI中位数与一条参考比较。18/24张通过在实际距离评分之前锁定的RGB几何门，另6张无几何预测。

| 共同有效18张（75%覆盖，7/8距离档） | MAE(cm)↓ | RMSE(cm)↓ | AbsRel(%)↓ | δ1(%)↑ | 误差≤10cm |
|---|---:|---:|---:|---:|---:|
| 原 DA3 |53.4897|54.8374|108.936|0|0/18|
| 原 DASC |55.7467|57.1976|112.508|0|0/18|
| 已知尺寸几何 |5.94985|7.43904|9.56462|100|12/18|
| DA3+已知尺寸几何锚点 |5.94985|7.43904|9.56462|100|12/18|

全部原24基线和共同18子集必须分开。18个有效几何结果均低估，60/80cm档MAE仍分别10.991/10.927cm；12/24即50%全样本同时通过门且误差≤10cm。6个拒绝为20档2、25档3、30档1，全部候选重投影RMS超过预锁容差，不依实际误差挑选。不报告虚构全24图几何MAE，也不宣称几何锚点证明任意物体、相机、场景或整图深度泛化。锚定同ROI按定义与单独几何中位数一致。

![同18图已知尺寸几何结果](figures/geometry_anchor_accepted_scatter.png)

[最新公开研究摘要](docs/research_report_public_zh.md) · [全部公开基准](results/public_summary.csv) · [原24实拍全部方法](results/real_nearfield/summary_24.csv) · [几何同18与原24对照](results/geometry_anchor/summary.csv) · [全部24逐图、6个失败](results/geometry_anchor/per_image_geometry_24.csv) · [场景bootstrap](results/scene_bootstrap_20000.json) · [冻结参数](results/frozen_calibration.json)

### 实拍公开副本与隐私
原照片24张皆4096×3072；公开副本去除EXIF，14张解码RGB逐像素原样，10张无损PNG仅遮挡木块几何区域之外的屏幕、笔记、手写标记。全部木块几何裁区像素与原图完全相同。逐图[公开清单](assets/real_nearfield/photo_manifest.csv)记录原/公开文件及解码RGB SHA256、公开图路径、遮挡坐标、必需相机参数及原模型规范深度缓存路径与SHA。模型预测来自**原完整RGB**，不是重新推理隐私遮挡图；归档中有24份原q及18份实际保存的锚定米制地图，保证数值回放可复核。彩色图仅用统一0–1m显示范围（大于1m显示饱和），评价不截断；红框之外没有实测深度。公开图像不代表授权再分发任意私人或第三方原数据。最终报告全文包含图像/内部材料，公版以可复核文字摘要替代旧版Word/PDF。

[实拍RGB目录](assets/real_nearfield/rgb) · [四案例公开图](figures/geometry_anchor_compact_cases_public.png) · [RGB角点冻结](scripts/geometry_anchor/locked_rgb_corners.json) · [预注册几何规则](scripts/geometry_anchor/geometry_stage_protocol.json) · [冻结几何预测](results/geometry_anchor/frozen_geometry_predictions.json) · [候选质量审计](results/geometry_anchor/geometry_candidate_audit.json)

## 快速复核（纯CPU，不下载模型或5GB公开数据）
建议 Python3.10，锁定依赖见 `requirements-replay.txt`。以下命令均要求新输出路径。

```bash
python -m pip install -r requirements-replay.txt
python scripts/reproduce_real.py --out runs/real_archive_replay
python scripts/scene_bootstrap.py --out runs/nyu_scene_bootstrap.json
python scripts/analyze_results.py --results results --out runs/archived_analysis
python scripts/plot_real_archive.py --out runs/real_cases.png
python -m unittest discover -s tests -v
```

`reproduce_real.py` 已实际使用冻结RGB角点与公开原q缓存复算24图基线、18图几何准入、ROI尺度与保存的18个深度图，未加载权重或用GT调整参数；[数值复核记录](results/geometry_anchor/public_replay_audit.json)。新版OpenCV数值差若改变预注册准入会显式中断而不是修改存档。此入口是已存结果的重放，不等于从遮挡照片重新推理。

## 环境和第三方资源 / 完整公开基准推理

原正式运行环境：Linux、Python3.10.22、Tesla V100 16GB、PyTorch2.0.1+cu117、torchvision0.15.2+cu117、CUDA11.7、xformers0.0.20、OpenCV4.11、NumPy1.26.4。历史依赖快照见 `config/environment_versions_original.txt`，可能含宿主复用导致的重复版本，并非可直接安装的pip lock。
- DA3官方代码：[Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)，固定提交 `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`，Apache-2.0。
- 米制权重：[DA3METRIC-LARGE官方固定revision与下载](config/model_distribution.md)，原文件1,336,734,448 bytes，SHA256 `bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776`。保留官方[许可文本](licenses/Depth-Anything-3.apache-2.0.txt)与引用，不使用Git LFS。
- [NYU Depth V2 官方站](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)：`nyu_depth_v2_labeled.mat` 与官方`splits.mat`。
- [iBims-1 官方站](https://www.asg.ed.tum.de/lmf/ibims1/)：core MATLAB 100图版；论文 [DOI](https://doi.org/10.1016/j.cviu.2019.102877)。
- 所有第三方资源由其原提供方分发，遵守其许可与引用。本仓库自编脚本不在未确认情况下声称新开源许可。原模型作者与来源参见[DA3模型分发说明](config/model_distribution.md)。

### 环境搭建（Linux，CUDA可用）

原方法完整推理需官方数据与模型，本次更新未重复训练或全量GPU推理；新环境根据实际CUDA/OS调整。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 third_party/Depth-Anything-3
git -C third_party/Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python -m pip install -r third_party/Depth-Anything-3/requirements.txt -c config/runtime_constraints.txt
python -m pip install -e third_party/Depth-Anything-3 --no-deps
mkdir -p models/da3metric
curl -fL --retry 3 -o models/da3metric/model.safetensors https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/4010e39f3634a45bc60553321fb49fb760bd594e/model.safetensors
cp config/DA3METRIC-LARGE.config.json models/da3metric/config.json
echo 'bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776  models/da3metric/model.safetensors' | sha256sum -c -
```

NYU使用原始对齐`rawDepths`，不使用插值填补`depths`；iBims无效/透明掩码点设NaN。固定历史清单SHA256 `91c491829823dfa29867fe3015a8f2cac8824e07e96b046cdc244e336b7c6ff1`。以下只在获得官方数据后执行，目标路径必须不存在：

```bash
python scripts/prepare_public_data.py --nyu-mat /path/to/nyu_depth_v2_labeled.mat --nyu-splits /path/to/splits.mat --ibims-mat-dir /path/to/ibims1_core_mat --out data/public_rgbd
# 将 <GPU_ID> 换成获准使用且空闲的单张GPU编号
export CUDA_VISIBLE_DEVICES=<GPU_ID>
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python scripts/reproduce_public.py --data data/public_rgbd --checkpoint models/da3metric --out runs/smoke --smoke
python scripts/reproduce_public.py --data data/public_rgbd --checkpoint models/da3metric --out runs/formal_public
```

`reproduce_public.py` 保持原DA3预处理、DASC数学、fit/val/test划分、场景与公开评分口径，仅移除旧几何测试专属分支。`results/protocol.json` 是历史正式运行协议；其中一处iBims无效值描述为zero，但原准备数组代表样本核对为NaN，评价一致排除非有限或[0.001,10]m之外GT。公开复现入口已用正确说明，历史基准表保持原值。

## 目录

- `scripts/`：数据预处理、公开基准推理、冻结几何、CPU档案复放与统计。
- `assets/real_nearfield/`：24张隐私审核公开RGB和关联清单。
- `results/`：原公开NYU/iBims/亮度/距离分层、真实24图全部成绩、原q、几何18预测、门限/拒绝、保存地图与审计。
- `figures/`：数值图与一个仅使用脱敏公开RGB的四案例图。
- `docs/`：最新公开学术摘要，不发布含内部信息的完整报告。
- `config/`：版本、环境、冻结模型来源、精确SHA、官方数据清单。
- `licenses/`：原DA3 Apache-2.0许可说明。

单目已知尺寸几何的经典方法见 [Collins 与 Bartoli, IJCV 2014](https://doi.org/10.1007/s11263-014-0725-5)、[OpenCV IPPE API](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)。DA3正式论文为 [Depth Anything 3, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e4cd50120b6d7e8daff1749d6bbaa889-Abstract-Conference.html)。本研究只涉及单目度量深度。
