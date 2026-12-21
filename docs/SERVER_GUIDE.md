# 独立 GPU 服务器部署与续跑实验指南

本指南用于在非 Colab 的 Linux GPU 服务器上搭建环境、复现已有基线，并衔接 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) 的结论继续推进后续实验。

---

## 1. 硬件与磁盘建议

| 实验线 | 最低显存 | 推荐 GPU | 磁盘需求（权重 + 数据 + 缓存） |
|---|---|---|---|
| **SmolVLM-256M × STL-10** | 8 GiB（BF16/FP16） | RTX 3090 / 4090 / L4 / A100 | ~10 GB |
| **Qwen3-VL-4B × CIFAR-10** | 24 GiB（BF16 + 梯度检查点） | RTX 4090 / L4 / A100 / H100 | ~25 GB（P2 含 DeepStack 缓存） |

> 强烈建议使用支持原生 **BF16** 的 Ampere 及以上架构 GPU（RTX 30/40 系、L4、A100、H100）。

---

## 2. 环境搭建

### 2.1 拉取代码并创建虚拟环境

```bash
git clone https://github.com/fly19260817/VLM-Reconstruction.git
cd VLM-Reconstruction

# 方式 A：使用 conda（推荐）
conda create -n vlm-recon python=3.11 -y
conda activate vlm-recon

# 方式 B：使用 venv
# python3 -m venv .venv && source .venv/bin/activate
```

### 2.2 安装 PyTorch 与依赖

```bash
# 按服务器 CUDA 版本安装 PyTorch（以 CUDA 12.4 为例，可按 nvidia-smi 调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装项目依赖（Qwen3-VL 需最新版 transformers）
pip install -r requirements.txt
pip install -U "transformers>=4.57.0"
```

### 2.3 验证 GPU 与库版本

```bash
nvidia-smi
python -c "import torch, torchvision, transformers; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported(), '| Transformers:', transformers.__version__)"
```

### 2.4 网络与缓存目录配置（按需）

```bash
# 1. 指定大盘存放 Hugging Face 缓存（避免占满系统盘 ~/.cache）
export HF_HOME=/data/hf_cache

# 2. 若服务器访问 Hugging Face 较慢，可启用镜像（二选一）
export HF_ENDPOINT=https://hf-mirror.com

# 3. 如有 HF Token，配置以解除限速
# export HF_TOKEN=hf_xxxxxxxxx

# 4. 多卡服务器指定单卡运行
export CUDA_VISIBLE_DEVICES=0
```

> 建议把上述 `export` 写入 `~/.bashrc` 或启动脚本，所有长耗时实验都在 **`tmux`** 或 **`screen`** 会话中运行，防止 SSH 断连导致训练中断：
> ```bash
> tmux new -s vlm
> ```

---

## 3. 恢复 Colab 备份结果（可选）

如果你之前下载了 `vlm_recon_results_20261220.zip`，上传至服务器后解压即可保留历史 JSON 报告、逐图指标与对比图：

```bash
mkdir -p history_colab
unzip vlm_recon_results_20261220.zip -d history_colab/
```

---

## 4. 两条实验线的运行命令

### 4.1 Qwen3-VL-4B-Instruct × CIFAR-10（当前主线）

所有产物默认写入 `--work-dir artifacts_qwen`（建议指向大容量数据盘，如 `/data/vlm_recon/artifacts_qwen`）：

```bash
export WORK_Q=/data/vlm_recon/artifacts_qwen
mkdir -p "$WORK_Q"

# 1. P0 数据流与过拟合核验（64 图，含自动下载 Qwen3-VL-4B 与 CIFAR-10，约 2–3 分钟）
python -u qwen_cifar.py p0 --work-dir "$WORK_Q" --seed 17 --micro-bs 4 2>&1 | tee logs_p0.log

# 2. P1 预实验（2,000 训练 / 500 验证：M, R8, A, B, C0, C, D, E，约 6–8 分钟）
#    24GB 卡可用 --micro-bs 8；40GB/80GB 卡可用 --micro-bs 16
python -u qwen_cifar.py p1 --work-dir "$WORK_Q" --seed 17 --micro-bs 8 --cache-bs 16 2>&1 | tee logs_p1.log

# 3. 第 10.1 节：中间层探测（第 9 / 18 / 27 / 36_pre / 36_post 层，约 2 分钟）
python -u qwen_cifar.py layers --work-dir "$WORK_Q" --split-stage p1 --seed 17 --cache-bs 16 2>&1 | tee logs_layers.log

# 4. P2 正式子集（10,000 训练 / 2,000 验证）
#    仅跑缓存基线 A/B/C0/C/E（约 6 分钟）：
python -u qwen_cifar.py p2 --work-dir "$WORK_Q" --seed 17 --cache-bs 32 --skip-d 2>&1 | tee logs_p2_nod.log

#    完整跑含 D（5 轮，约 40–60 分钟，视 GPU 吞吐而定）：
python -u qwen_cifar.py p2 --work-dir "$WORK_Q" --seed 17 --micro-bs 8 --cache-bs 32 2>&1 | tee logs_p2_full.log
```

### 4.2 SmolVLM-256M-Instruct × STL-10（已完成阶段 1–9，如需复现或补测）

```bash
export WORK_S=/data/vlm_recon/artifacts_smol
mkdir -p "$WORK_S"

# 下载与视觉特征缓存
python -u download.py --work-dir "$WORK_S"
python -u pilot.py prepare --work-dir "$WORK_S"
python -u reference.py --work-dir "$WORK_S"

# 初测三组对照
python -u pilot.py full  --work-dir "$WORK_S" --seed 17 --steps 1000
python -u pilot.py fixed --work-dir "$WORK_S" --seed 17 --steps 1000
python -u pilot.py pool  --work-dir "$WORK_S" --seed 17 --steps 1000
python -u compare.py     --work-dir "$WORK_S" --seed 17

# 阶段 4–6（R8 / AE16 / V16 / H16 / Q16 / Q16-Mix）
for g in r8 ae16 v16 h16 q16 q16_mix compare; do
  python -u stage46.py "$g" --work-dir "$WORK_S" --seed 17
done

# 阶段 7–9（局部探测、P0-P4 消融、4k 长日程、V64、PCA-16/E12-16、Q-Global/Q-Local）
python -u stage7.py  --work-dir "$WORK_S"
python -u stage89.py 8a --work-dir "$WORK_S" --seed 17
python -u stage89.py 8b --work-dir "$WORK_S" --seed 17 --proj P0 --steps 4000
python -u stage89.py 8c --work-dir "$WORK_S" --seed 17 --proj P0 --include-v16-wide
python -u stage89.py 8d --work-dir "$WORK_S" --seed 17 --proj P0 --vit-layer E12
python -u stage89.py 9b --work-dir "$WORK_S" --seed 17 --proj P0 --steps 1000 --q-modes base global local
```

---

## 5. 下一步最值得优先做的实验清单

结合 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md) 已得出的全部证据，在新服务器上建议按以下优先级推进：

1. **【最高优先级】Qwen3-VL-4B 中间层（第 9 / 18 层）可学习 Query（Group D）**：
   - 已知第 9 层原视觉位 `E-L9`（15.54 dB）借 DeepStack 视觉注入反超 Merger `B`（14.95 dB），且未训练的固定 Query 在第 18 层（13.65 dB / SSIM 0.1530）已优于末层第 36 层。
   - 建议在 `qwen_cifar.py` 中给 Group D 增加 `--readout-layer 9` / `18` 选项，验证从早期/中层读出可学习 Query 能否显著突破末层天花板并追近甚至超过 `B`。
2. **【优先级 2】Qwen3-VL-4B P2 完整对比与多种子复验（Seeds 17, 29, 43）**：
   - 若中间层 Query 在 P1 上显著优于 `C` 且接近/超过 `B`，在 P2（10,000 / 2,000）上跑完整 `D` 并用 3 个种子复验，同时补齐手册第 10.2 节的「视觉塔可学习交叉注意力池化对照」。
3. **【优先级 3】语义线性探测（可选补充）**：
   - 在 SmolVLM 或 Qwen3-VL 已保存的冻结 latent 上跑线性分类评估（`python diagnostics.py stage4-probe`），把「像素重建弱但语义强」与「像素和语义均弱」区分开。
4. **【最终阶段】官方测试集 / 内部留出集一次性评估**：
   - 在架构、读取层、超参数和种子全部锁定之后，才打开 CIFAR-10 官方 10,000 张测试集（或 STL-10 内部留出集）执行一次最终评估并记录。

---

## 6. 常见问题排查

- **显存 OOM**：在 `qwen_cifar.py` 中调小 `--micro-bs`（如 `8 → 4 → 2`，代码已按有效 batch 32 自动梯度累积并正确加权尾批），或调小 `--cache-bs 8`。
- **多卡机器默认占满 0 号卡**：务必通过 `CUDA_VISIBLE_DEVICES=<gpu_id>` 指定空闲卡。
- **P2 缓存占用磁盘**：`p2_train_s17.pt` 含 10,000 张图的 `vis_64` 与 3 组 DeepStack 特征（约 12–13 GB）；如果磁盘紧张且不跑在线 `D`，可只保留 `b_feats / c0_feats / e_feats`（仅 ~1.5 GB）。
- **实验结果同步回仓库**：切勿把 `artifacts/`、`artifacts_qwen/` 下的模型权重和大 `.pt` 缓存提交到 Git（已在 `.gitignore` 中排除），只需把整理好的 Markdown 报告或精选小图提交即可。
