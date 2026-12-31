# 室内单目度量深度估计的可靠性研究

**基于 Depth Anything 3 的距离自适应尺度校准与已知尺寸辅助**

 <img width="699" height="334" alt="image" src="https://github.com/user-attachments/assets/1e8ed63c-859d-46a8-8b48-8d2cf424a050" /> 


## 1. 研究问题与动机

单幅 RGB 图像的远近关系和空间结构正确，并不意味着绝对米制尺度可靠。本研究围绕室内单目度量深度的尺度偏差、跨域可靠性与真实近距测量展开，检验无物体尺寸先验的统计校准，以及具备可信尺寸先验时的几何锚点辅助。重点比较校准精度与适用边界，而非重新设计或训练主干网络。

固定 Depth Anything 3 Metric-Large 预训练权重与单目RGB输入，不重训主干。依据推理时是否已知目标物体的物理尺寸采用两个尺度策略：
- **尺寸未知：**DASC 是预测距离条件的五节点分段线性倍率校准，从 NYU Depth V2 合法训练图拟合，按场景互斥验证集选择，冻结后评价同域/跨域；实拍24图不参与任何拟合或选型。
- **尺寸已知：**用单图可见矩形实际宽20 mm、高100 mm和近似相机K/D，通过预锁RGB角点与几何质量门计算轴向深度锚点，再统一缩放原DA3。尺寸是额外物理先验，不是纯RGB模型增强。几何门未通过则该分支不输出可靠几何尺度。

## 2. 共享单目基线与双条件校准方法

### 2.1 共享 DA3 度量深度基线

输入单幅 RGB 图像和相机内参，冻结官方 DA3Metric-Large。DINOv2 ViT-L 编码器提取四层多尺度特征，DPT 解码头恢复单通道规范深度 $q$。设原图网格宽高为 $W,H$，处理网格为 $w,h$，相机焦距为 $f_x,f_y$（像素），处理网格平均焦距为 $f_p$，$B$ 表示双线性恢复至原图网格：

$$
f_p=\frac{f_x w/W+f_y h/H}{2},\qquad D=B(q\cdot f_p/300).
$$

本实验采用官方 `process_res=504` 与 `upper_bound_resize`；所有方法从同一原始米制深度 $D$ 开始，不更新 DA3 权重，也不串联两个校准分支。

### 2.2 条件 A：尺寸未知，五节点距离自适应尺度校准（DASC）

对照为原始预测 $T_0(D)=D$、全局比例 $T_s(D)=cD$ 和仿射 $T_a(D)=aD+b$。DASC 固定五个预测距离节点 0.5、1.5、3、6、9 m；设 $t_j,t_{j+1}$ 为相邻节点、$s_j,s_{j+1}$ 为对应倍率：

$$
\alpha=\operatorname{clip}\!\left(\frac{D-t_j}{t_{j+1}-t_j},0,1\right),\quad
g(D)=(1-\alpha)s_j+\alpha s_{j+1},\quad
T_d(D)=D\cdot g(D).
$$

节点区间外沿用最近端点倍率，不截断原始深度。五项倍率在 NYU 拟合组按图等权岭回归，正则化使倍率接近 1；将求得参数逐项限制在 [0.8,1.2]。验证组按逐图平均 MAE 选型，测试前冻结全部参数。各未知尺寸组最终预测下限为 0.001 m。完整参数和选型见 [冻结参数](results/frozen_calibration.json)，实现见 [公开基准脚本](scripts/reproduce_public.py)。

### 2.3 条件 B：尺寸已知，平面几何锚点辅助

从同一单张 RGB 预先锁定木块正面的四边及交点。已知正面宽 0.020 m、高 0.100 m，并使用旧相机标定的 $K$ 与畸变参数，去畸变后通过 IPPE 平面投影求解 $(R,t)$；物理尺寸是额外先验，不是模型标签，也不输入 DASC。令 $n=Re_3$、$c=n^\top t$，去畸变归一化像素为 $x,y$，定义几何轴向深度和共同 ROI 中位数：

$$
Z_{\mathrm{geo}}(x,y)=\frac{c}{n_xx+n_yy+n_z},\quad
z_{\mathrm{geo}}=\operatorname{median}_{\mathrm{ROI}}(Z_{\mathrm{geo}}),\quad
D_{\mathrm{anchor}}=\frac{z_{\mathrm{geo}}}{\operatorname{median}_{\mathrm{ROI}}(D)}D.
$$

几何候选须满足正深度、有限性等条件；预锁回投影 RMS 门限为 $\max(4.5\ \mathrm{px},2\max_j\tau_j)$，$\tau_j$ 为边线拟合容差。与最小 RMS 相差 1 px 以内的候选若 ROI 深度跨度超出 $\max(0.05\ \mathrm{m},0.10z_{\mathrm{geo}})$ 则拒绝。不通过则无可靠几何预测，不视为零误差。几何与原始 DA3 同 ROI 中位数的尺度传递仅在有效图评价；参考距离不参与候选选择。详见 [几何阶段协议](scripts/geometry_anchor/geometry_stage_protocol.json)、[几何实现](scripts/geometry_anchor/geometry_anchor_predict.py) 与 [候选审计](results/geometry_anchor/geometry_candidate_audit.json)。

## 3. 数据与实验设计

| 数据 | 数量和划分 | 用途 |
|---|---|---|
| NYU Depth V2 官方开发集 | 795 张：644 拟合（199 场景）、151 验证（50 场景） | 拟合校准参数与选型，场景互斥 |
| NYU Depth V2 官方测试集 | 654 张 / 215 场景 | 同域测试，含 60 张固定图像的数字亮度对照 |
| iBims-1 | 100 张 | 外部跨域测试，冻结参数，不参与选型 |
| 自采室内木块 | 24 张 / 8 档，每档 3 张，同一场景 | 独立直尺近似参考下的未知/已知尺寸条件评价；不用于模型训练或校准拟合 |

公开数据仅使用有效参考像素 $0.001\le Z\le10$ m，排除非有限和指定无效区域。公开集每图先在共同有效像素内计算指标，再按图等权聚合；真实图则取锁定木块正面 ROI 中位数作为每图一个预测值，对这些预测值与近似尺测参考计算指标。两个评价口径不混合。

| 指标 | 含义（$P$ 为预测，$Z$ 为参考，尖括号为均值） |
|---|---|
| MAE ↓ | 平均绝对误差 $\langle\lvert P-Z\rvert\rangle$，单位 m 或 cm |
| RMSE ↓ | 均方根误差 $\sqrt{\langle(P-Z)^2\rangle}$，单位 m 或 cm |
| AbsRel ↓ | 平均绝对相对误差 $100\langle\lvert P-Z\rvert/Z\rangle$%，单位 % |
| δ₁ ↑ | 满足 $\max(P/Z,Z/P)<1.25$ 的比例，表中以 % 报告 |
| Coverage ↑ | 几何质量门通过图数 / 24；同时报告拒绝图和有效子集误差 |

## 4. 实验结果与失败分析

### 4.1 公开数据/尺寸未知

| 数据集 | 方法 | MAE (m) ↓ | RMSE (m) ↓ | AbsRel (%) ↓ | δ₁ (%) ↑ |
|---|---|---:|---:|---:|---:|
| NYU 654 | 原始 DA3 | 0.202762 | 0.293278 | 7.263 | 96.464 |
| NYU 654 | 全局比例 | 0.181470 | 0.268716 | 6.814 | 96.332 |
| NYU 654 | 全局仿射 | 0.182918 | 0.269377 | 6.981 | 96.218 |
| NYU 654 | DASC | 0.181098 | 0.267510 | 6.746 | 96.364 |
| iBims-1 100 | 原始 DA3 | 0.213807 | 0.288735 | 7.444 | 95.890 |
| iBims-1 100 | 全局比例 | 0.238940 | 0.318929 | 8.550 | 93.439 |
| iBims-1 100 | 全局仿射 | 0.240105 | 0.318598 | 8.680 | 93.165 |
| iBims-1 100 | DASC | 0.255908 | 0.333405 | 8.883 | 93.184 |

NYU的795开发图划分为644拟合/151场景互斥验证。DASC相较固定全局比例只多降低0.372 mm，按215测试场景重抽样20,000次的95%配对区间[−2.71,+1.94]mm跨零；相较原DA3配对差−21.664mm，区间[−30.02,−12.95]mm。不能宣称五节点独立收益稳定或跨域增强。

距离分层和数字亮度扰动进一步说明：DASC 不能保证每个距离区间或亮度条件改善；外域 iBims-1 MAE 增加 19.69%，不应将同域收益解释为普适性能提升。见 [距离分层](results/distance_summary.csv)、[亮度对照](results/brightness_summary.csv)、[逐图指标](results/public_per_image.csv)。

### 4.2 真实场景/已知尺寸几何锚点

24图来自同一室内场景8档名义后表面距离，每档3张。近似参考深度为名义直尺后表面距离减木块厚18 mm；近似相机内参来自上一标定会话（同设备横图坐标换算），非精密整图GT。固定木块内部ROI，以每图ROI中位数与一条参考比较。尺寸未知条件全24图中，原DA3 MAE为48.1146 cm、DASC为49.7938 cm；全部高估且δ₁均为0。18/24张通过在实际距离评分之前锁定的RGB几何门，另6张无几何预测。

| 共同有效18张（75%覆盖，7/8距离档） | MAE(cm)↓ | RMSE(cm)↓ | AbsRel(%)↓ | δ1(%)↑ | 误差≤10cm |
|---|---:|---:|---:|---:|---:|
| 原 DA3 |53.4897|54.8374|108.936|0|0/18|
| 原 DASC |55.7467|57.1976|112.508|0|0/18|
| 已知尺寸几何 |5.94985|7.43904|9.56462|100|12/18|
| DA3+已知尺寸几何锚点 |5.94985|7.43904|9.56462|100|12/18|

全部原24基线和共同18子集必须分开。18个有效几何结果均低估，60/80cm档MAE仍分别10.991/10.927cm；12/24即50%全样本同时通过门且误差≤10cm。6个拒绝为20档2、25档3、30档1，全部候选重投影RMS超过预锁容差，不依实际误差挑选。不报告虚构全24图几何MAE，也不宣称几何锚点证明任意物体、相机、场景或整图深度泛化。锚定同ROI按定义与单独几何中位数一致。

![同18图已知尺寸几何结果](figures/geometry_anchor_accepted_scatter.png)

[最新公开研究摘要](docs/research_report_public_zh.md) · [全部公开基准](results/public_summary.csv) · [原24实拍全部方法](results/real_nearfield/summary_24.csv) · [几何同18与原24对照](results/geometry_anchor/summary.csv) · [全部24逐图、6个失败](results/geometry_anchor/per_image_geometry_24.csv) · [场景bootstrap](results/scene_bootstrap_20000.json) · [冻结参数](results/frozen_calibration.json)

## 5. 原始采集数据与测量记录

| 名义尺测背距 (cm) | 20 | 25 | 30 | 40 | 50 | 60 | 80 | 90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 木块前表面近似参考 (cm) | 18.2 | 23.2 | 28.2 | 38.2 | 48.2 | 58.2 | 78.2 | 88.2 |
| 图数 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

名义读数为直尺估计的镜头至木块背面距离，扣除木块厚度 1.8 cm 后作为前表面近似轴向参考；尺测起止点、分段测量、拍摄姿态与相机内参均存在不确定性，不能称为精密全图深度真值。

- [24 张真实距离测量及 ROI 清单（CSV）](results/real_nearfield/measurement_and_roi_manifest_24.csv)：逐图文件名、名义背距、表面修正、近似参考深度、ROI 坐标、原始照片 SHA256 和预测缓存来源。
- [自采图像公开清单（CSV）](assets/real_nearfield/photo_manifest.csv)：公开 RGB 路径、原/公开文件 SHA256、隐私处理及缓存信息。
- [全部 24 图逐图评价](results/geometry_anchor/per_image_geometry_24.csv) 与 [按距离档覆盖率](results/geometry_anchor/coverage_by_distance.csv)：几何接受或拒绝、预测、误差及覆盖。

### 实拍公开副本与隐私
原照片24张皆4096×3072；公开副本去除EXIF，14张解码RGB逐像素原样，10张无损PNG仅遮挡木块几何区域之外的屏幕、笔记、手写标记。全部木块几何裁区像素与原图完全相同。逐图[公开清单](assets/real_nearfield/photo_manifest.csv)记录原/公开文件及解码RGB SHA256、公开图路径、遮挡坐标、必需相机参数及原模型规范深度缓存路径与SHA。模型预测来自**原完整RGB**，不是重新推理隐私遮挡图；归档中有24份原q及18份实际保存的锚定米制地图，保证数值回放可复核。彩色图仅用统一0–1m显示范围（大于1m显示饱和），评价不截断；红框之外没有实测深度。公开图像不代表授权再分发任意私人或第三方原数据。最终报告全文包含图像/内部材料，公版以可复核文字摘要替代旧版Word/PDF。

[实拍RGB目录](assets/real_nearfield/rgb) · [四案例公开图](figures/geometry_anchor_compact_cases_public.png) · [RGB角点冻结](scripts/geometry_anchor/locked_rgb_corners.json) · [预注册几何规则](scripts/geometry_anchor/geometry_stage_protocol.json) · [冻结几何预测](results/geometry_anchor/frozen_geometry_predictions.json) · [候选质量审计](results/geometry_anchor/geometry_candidate_audit.json)

## 6. 快速复核（纯CPU，不下载模型或5GB公开数据）
建议 Python3.10，锁定依赖见 `requirements-replay.txt`。在仓库根目录运行，下列命令均要求新输出路径。

```bash
python3.10 -m venv .venv-replay
source .venv-replay/bin/activate
python -m pip install -r requirements-replay.txt
python scripts/reproduce_real.py --out runs/real_archive_replay
python scripts/scene_bootstrap.py --out runs/nyu_scene_bootstrap.json
python scripts/analyze_results.py --results results --out runs/archived_analysis
python scripts/plot_real_archive.py --out runs/real_cases.png
python -m unittest discover -s tests -v
```

`reproduce_real.py` 已实际使用冻结RGB角点与公开原q缓存复算24图基线、18图几何准入、ROI尺度与保存的18个深度图，未加载权重或用GT调整参数；[数值复核记录](results/geometry_anchor/public_replay_audit.json)。新版OpenCV数值差若改变预注册准入会显式中断而不是修改存档。此入口是已存结果的重放，不等于从遮挡照片重新推理。

## 7. 环境和第三方资源 / 完整公开基准推理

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
# 输入获准使用且空闲的单张 GPU 编号
read -r -p "GPU ID: " GPU_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python scripts/reproduce_public.py --data data/public_rgbd --checkpoint models/da3metric --out runs/smoke --smoke
python scripts/reproduce_public.py --data data/public_rgbd --checkpoint models/da3metric --out runs/formal_public
```

`reproduce_public.py` 保持原DA3预处理、DASC数学、fit/val/test划分、场景与公开评分口径，仅移除旧几何测试专属分支。`results/protocol.json` 是历史正式运行协议；其中一处iBims无效值描述为zero，但原准备数组代表样本核对为NaN，评价一致排除非有限或[0.001,10]m之外GT。公开复现入口已用正确说明，历史基准表保持原值。

## 8. 目录

- `scripts/`：数据预处理、公开基准推理、冻结几何、CPU档案复放与统计。
- `assets/real_nearfield/`：24张隐私审核公开RGB和关联清单。
- `results/real_nearfield/measurement_and_roi_manifest_24.csv`：真实距离测量与 ROI 原始记录；`gt_m` 是近似前表面参考，而非精密逐像素真值。
- `results/`：原公开NYU/iBims/亮度/距离分层、真实24图全部成绩、原q、几何18预测、门限/拒绝、保存地图与审计。
- `figures/`：数值图与一个仅使用脱敏公开RGB的四案例图。
- `docs/`：最新公开学术摘要，不发布含内部信息的完整报告。
- `config/`：版本、环境、冻结模型来源、精确SHA、官方数据清单。
- `licenses/`：原DA3 Apache-2.0许可说明。

单目已知尺寸几何的经典方法见 [Collins 与 Bartoli, IJCV 2014](https://doi.org/10.1007/s11263-014-0725-5)、[OpenCV IPPE API](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)。DA3正式论文为 [Depth Anything 3, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e4cd50120b6d7e8daff1749d6bbaa889-Abstract-Conference.html)。本研究只涉及单目度量深度。
