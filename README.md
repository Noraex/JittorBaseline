# Point Cloud Denoising Baseline

这是一个基于 Jittor 的点云降噪实验框架，包含训练、推理、结果打包和本地验证流程。仓库只保存代码、配置、数据划分和可选的 baseline checkpoint；完整数据集不放在 GitHub 中。

## 环境准备

建议在 Linux 或 WSL 环境中运行。

```bash
conda create -n jittor python=3.9 -y
conda activate jittor
conda install -c conda-forge gcc=10 gxx=10 libgomp -y
python -m pip install -r requirements.txt
```

如果使用 GPU，请确认 Jittor 能正常启用 CUDA。配置文件中的 `runtime.use_cuda` 控制是否使用 GPU。

`requirements.txt` 也包含了可视化脚本需要的依赖：

- `open3d`：打开交互式点云窗口
- `matplotlib`：当 Open3D GUI 不可用时，保存对比预览图

## 数据集位置

请把数据集解压到仓库根目录，保持下面的目录结构：

```text
dataset_train/
  shapenet/<synset_id>/<model_id>/models/model_normalized.obj

dataset_test_noisy/
  shapenet/<synset_id>/<model_id>/noisy.npy
```

当前代码默认读取：

- 训练集：`dataset_train/`
- 测试噪声点云：`dataset_test_noisy/`
- 训练划分：`datalist/train.txt`
- 验证划分：`datalist/validate.txt`
- 测试划分：`datalist/test.txt`

数据集体积较大，不要上传到 GitHub。队友只需要把数据放到上述位置即可复现。

## 训练

运行：

```bash
python run.py --task configs/task/train_vm.yaml
```

训练入口配置是 `configs/task/train_vm.yaml`。它会继续读取：

- 数据配置：`configs/data/train.yaml`
- 模型配置：`configs/model/vm.yaml`
- 增强和 patch 配置：`configs/transform/vm.yaml`
- 系统配置：`configs/system/vm.yaml`

每次训练会在 `experiments/` 下新建带时间戳的子目录（如 `experiments/20260522_193045/`），其中包含各 epoch 的 `checkpoint_{epoch}.pkl` 和完整训练日志 `log.txt`。当前仓库可以保留一个 baseline：

```text
experiments/checkpoint_0.pkl
```

## 推理

推理前确认 `configs/task/predict_vm.yaml` 里的 checkpoint 路径正确：

```yaml
load_ckpt: experiments/checkpoint_0.pkl
```

然后运行：

```bash
python run.py --task configs/task/predict_vm.yaml
```

推理结果会输出到：

```text
results/dataset_test_noisy/shapenet/<synset_id>/<model_id>/denoised.npy
```

## 打包提交结果

如果比赛要求提交 `shapenet/` 目录，可以进入结果目录后打包：

```bash
cd results/dataset_test_noisy
zip -r ../../results.zip shapenet
```

最终压缩包结构应为：

```text
results.zip
  shapenet/
    <synset_id>/
      <model_id>/
        denoised.npy
```

每个 `denoised.npy` 应该是 `float32`，形状为 `(N, 3)`，并且点数 `N` 要和对应的 `noisy.npy` 一致。

## 验证方式

本地评估脚本是 `evaluate.py`。如果有干净点云 ground truth，可以计算 CD 分数：

```bash
python evaluate.py \
  --pred_dir ./results/dataset_test_noisy \
  --gt_dir ./test_gt \
  --noisy_dir ./dataset_test_noisy \
  --workers 8 \
  --verbose
```

如果还想计算 P2S，并且 `dataset_train/` 中有对应 mesh，可以额外传入：

```bash
python evaluate.py \
  --pred_dir ./results/dataset_test_noisy \
  --gt_dir ./test_gt \
  --noisy_dir ./dataset_test_noisy \
  --mesh_dir ./dataset_train \
  --workers 8 \
  --verbose
```

如果比赛没有公开 ground truth，则主要通过提交平台分数验证。

## 可视化结果

可以用 `tools/visualize_npy_open3d.py` 对比噪声点云和推理后的点云。

按样本相对路径查看：

```bash
python tools/visualize_npy_open3d.py \
  --sample shapenet/<synset_id>/<model_id> \
  --noisy_root dataset_test_noisy \
  --denoised_root results/dataset_test_noisy
```

也可以直接指定两个 `.npy` 文件：

```bash
python tools/visualize_npy_open3d.py \
  --noisy dataset_test_noisy/shapenet/<synset_id>/<model_id>/noisy.npy \
  --denoised results/dataset_test_noisy/shapenet/<synset_id>/<model_id>/denoised.npy
```

常用参数：

- `--mode side_by_side`：左右对比，默认模式
- `--mode overlay`：红蓝叠加对比
- `--mode denoised`：只看降噪结果
- `--max_points 50000`：最多显示多少点，点太多时可以调小
- `--save_png preview.png`：没有图形界面时保存预览图

## 调参位置

最常调的参数在下面几个文件里：

```text
configs/task/train_vm.yaml
configs/model/vm.yaml
configs/transform/vm.yaml
configs/transform/predict.yaml
```

常见调参项：

- `configs/task/train_vm.yaml`
  - `trainer.epochs`：训练轮数
  - `optimizer.lr`：学习率
  - `optimizer.weight_decay`：权重衰减
  - `seed`：随机种子
- `configs/model/vm.yaml`
  - `frame_knn`：局部邻域大小
  - `num_train_points`：训练时使用的点数
  - `feat_embedding_dim`：特征维度
  - `decoder_hidden_dim`：解码器隐藏层维度
  - `dsm_sigma`：噪声尺度相关参数
- `configs/transform/vm.yaml`
  - `sample.num_samples`：采样点数量
  - `sample.num_vertex_samples`：mesh 顶点采样数量
  - `add_noise.noise_std_min/max`：训练噪声范围
  - `patch.patch_size`：每个 patch 的点数
  - `patch.num_patches`：每个样本采几个 patch
- `configs/transform/predict.yaml`
  - 推理阶段 patch 和采样策略，调大会更慢，但可能更稳定。

建议每次只改一到两个参数，并记录对应 checkpoint、配置文件和验证分数，方便回退和比较。

## 仓库中应该保留的内容

建议上传：

```text
README.md
requirements.txt
run.py
evaluate.py
configs/
datalist/
src/
tools/visualize_npy_open3d.py
experiments/checkpoint_0.pkl
```

不要上传：

```text
dataset_train/
dataset_test_noisy/
results/
__pycache__/
*.pyc
*.zip
*.tar.gz
```
