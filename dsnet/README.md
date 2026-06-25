# DSNet 的 Jittor 复现

本目录复现论文 **Routing on Demand: DSNet for Efficient Progressive Point Cloud Denoising**，并适配当前比赛的 ShapeNet 点云去噪提交格式。

## 复现边界

论文声明的官方仓库 `https://github.com/cz-61/DSNet` 截至检查时只有 README，没有可运行代码、配置、权重或环境文件。因此本实现以论文结构和公式为准，并复用比赛 starter code 的数据/训练系统。

已实现的核心部分：

- 法向相似度判别器；
- 4 个渐进式去噪阶段；
- NAA 编码、距离插值、局部 cross-attention 解码；
- 动态路由：每个 patch 选择入口阶段，并在每一步后重新判别是否跳阶段；
- 渐进中间目标、Chamfer/P2S 指标项与 displacement 监督；
- patch-based 推理和加权融合，保证输出点数、顺序和 dtype 满足比赛要求。

注意：论文 Eq. (5) 的印刷公式和文字/图示意图相反。原式会让 `rho=0` 的高噪声 patch 进入最后阶段；本实现按论文文字和实验意图修正为：低 `rho` 从早期阶段开始，高 `rho` 跳到后期阶段。

## 从 straightpcf_v2 移植的设计

你同伴的 `straightpcf_v2` 分支里有两处非常值得吸收：

1. 更丰富的数据增强：
   - 普通 Gaussian；
   - 大幅 Gaussian；
   - Laplace；
   - 各向异性噪声；
   - 局部密度洞，并通过 bootstrap 保持点数不变。

2. 更贴近比赛指标的 loss 分块：
   - 渐进阶段 CD：`progressive_cd`；
   - 位移监督：`disp`；
   - 最终 Chamfer：`final_chamfer`；
   - 最终 P2S 近似项：`final_p2s`；
   - 判别器 rho 回归：`rho`。

这些设计已被移植到 DSNet：

- `dsnet/transforms.py` 新增 `DSNetAdvancedNoise`；
- `dsnet/configs/transform/dsnet.yaml` 使用 straightpcf_v2 的混合噪声比例；
- `dsnet/model.py` 新增最终 Chamfer/P2S 子集指标 loss；
- `dsnet/configs/task/train_dsnet.yaml` 改成可调的分块 loss 权重。

## 目录

```text
dsnet/
  blocks.py                 # EdgeConv、NAA、U-Net、cross-attention
  model.py                  # 训练 loss、动态路由、patch 推理与融合
  routing.py                # 决策函数
  transforms.py             # DSNet 专用增强与 patch sampler
  run.py                    # 训练/推理入口
  configs/
  tools/validate_submission.py
```

## 环境

建议 Linux/WSL + Python 3.9 + Jittor：

```bash
conda create -n dsnet-jittor python=3.9 -y
conda activate dsnet-jittor
pip install -r dsnet/requirements.txt
```

## 训练

从仓库根目录执行：

```bash
python dsnet/run.py --task configs/task/train_discriminator.yaml
```

然后把判别器 checkpoint 写入 `dsnet/configs/task/train_dsnet.yaml` 的 `load_ckpt`，再训练完整 DSNet：

```bash
python dsnet/run.py --task configs/task/train_dsnet.yaml
```

## 推理与提交检查

把最终 checkpoint 写入 `dsnet/configs/task/predict_dsnet.yaml`：

```bash
python dsnet/run.py --task configs/task/predict_dsnet.yaml
```

输出位置：

```text
dsnet/results_dsnet/shapenet/<synset_id>/<model_id>/denoised.npy
```

提交前检查：

```bash
python dsnet/tools/validate_submission.py
```

然后打包 `dsnet/results_dsnet/shapenet` 为比赛要求的 zip。

## 建议实验顺序

1. 先用 `dynamic_training: false` 或 `static_route: true` 做稳定预热；
2. 再启用动态路由；
3. 分别扫 `final_chamfer/final_p2s/disp` 权重；
4. 如果 P2S 偏差大，优先降低 `final_chamfer` 或提高 `disp`，避免过度平滑；
5. 重点调 `route_beta`、`normal_gamma`、`predict_seed_k` 和 `predict_blend_sharpness`。
