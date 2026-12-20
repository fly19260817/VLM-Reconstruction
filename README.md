# VLM-Reconstruction

单卡实验代码与 Colab Notebook，用于探测冻结 `SmolVLM-256M-Instruct` 末层（及中间层）少量特殊 query token 能向单步 RGB 解码器传递多少样本级图像信息。

## 目录结构

```text
├── download.py                         # 下载 SmolVLM-256M-Instruct 权重与 tanganke/stl10 训练分片
├── pilot.py                            # 主实验入口：prepare / full / fixed / pool / pool64 / free_latent
├── reference.py                        # 非学习像素参考基线：训练均值图与 4×4 / 8×8 / 16×16 缩略图
├── compare.py                          # 汇总指标表、配对分层 bootstrap 95% 区间与 10 类对比图
├── diagnostics.py                      # 下一轮诊断实验（Stage 1 ~ Stage 4）
├── requirements.txt
├── notebooks/
│   └── vlm_reconstruction_colab.ipynb  # Colab 一键实验 Notebook
└── src/vlm_recon/
    ├── config.py                       # 固定常量与实验配置
    ├── data.py                         # STL-10 分层切分（seed 1138: 4000/500/500）与采样序列
    ├── vlm.py                          # SmolVLM 视觉特征缓存与手工序列前向
    ├── decoders.py                     # MaskedTransformerDecoder（1,262,640 参数）与 SpatialConvDecoder
    ├── metrics.py                      # PSNR、16×16 低频 PSNR、RGB MAE、同类循环错配与分层 bootstrap
    ├── trainer.py                      # 训练、验证与冻结 latent 线性分类评估
    ├── utils.py                        # 随机种子、余弦预热调度、显存统计与 JSON 工具
    └── viz.py                          # 验证集每类首张图对比网格绘制
```

## 快速开始（推荐在 Google Colab 运行）

直接打开 [notebooks/vlm_reconstruction_colab.ipynb](notebooks/vlm_reconstruction_colab.ipynb)，或在 GPU 环境中依次执行：

```bash
pip install -r requirements.txt

# 1. 下载模型与数据、分层切分并缓存视觉塔特征
python download.py
python pilot.py prepare
python reference.py

# 2. 复现初测三组对照（seed=17, 1000 步）
python pilot.py full
python pilot.py fixed
python pilot.py pool
python compare.py
```

## 下一轮诊断实验

```bash
# Stage 1: 32 张图过拟合上限检验（2,000 步：free_latent / pool / full）
python diagnostics.py stage1

# Stage 2: 4×4 空间卷积上采样解码器 + 64 token 诊断对照
python diagnostics.py stage2

# Stage 3a: 中间层探测（第 10 / 20 / 30 层）
python diagnostics.py stage3-layers

# Stage 3b: 固定 1,024 标量的瓶颈形状对比（8×128 / 16×64 / 32×32）
python diagnostics.py stage3-shape

# Stage 4a: 多种子验证（17 / 23 / 41）与门槛检查
python diagnostics.py stage4-multiseed

# Stage 4b: 冻结 latent 线性分类评估
python diagnostics.py stage4-probe
```

> 默认仅在 `val` 集上评估；达到预设门槛后可通过 `--eval-split holdout` 显式打开内部留出集。
