# ASDN 点云降噪复现说明

这个目录是 ASDN（You Should Learn to Stop Denoising on Point Clouds in Advance）的 Jittor 复现版本，用于本次点云降噪比赛。代码放在 `asdn/` 下，数据集和划分文件沿用仓库根目录。

## 目录结构

```text
Competition/
  dataset_train/
    shapenet/<synset_id>/<model_id>/models/model_normalized.obj
  dataset_test_noisy/
    shapenet/<synset_id>/<model_id>/noisy.npy
  datalist/
    train.txt
    validate.txt
    test.txt
  asdn/
    configs/
    src/
    run.py
    evaluate.py
    requirements.txt
```

不要把完整数据集、预测结果、临时实验目录、压缩包和大 checkpoint 提交到 GitHub。当前只额外提交了一个小的 classifier 参考权重：

```text
asdn/experiments_classifier/20260610_203802/classifier_44.pkl
```

## 环境准备

建议在 Linux 或 WSL 环境运行：

```bash
conda create -n jittor39 python=3.9 -y
conda activate jittor39
conda install -c conda-forge gcc=10 gxx=10 libgomp -y
python -m pip install -r asdn/requirements.txt
```

后续命令默认从 `asdn/` 目录执行：

```bash
cd /path/to/Competition/asdn
```

是否使用 GPU 由各 task 配置里的 `runtime.use_cuda` 控制，正式训练一般设为 `1`。

## 数据集放置

ASDN 配置默认读取上一级目录的数据：

```text
../dataset_train
../dataset_test_noisy
../datalist/train.txt
../datalist/validate.txt
../datalist/test.txt
```

训练阶段从 `../dataset_train` 的 ShapeNet `.obj` 网格在线采样干净点云，并在 transform 中加噪。预测阶段读取 `../dataset_test_noisy` 中的 `noisy.npy`。

如果要换数据划分，主要改：

```text
configs/data/train_asdn.yaml
configs/data/train_classifier.yaml
configs/data/predict.yaml
```

## 快速自检

小规模 debug 训练：

```bash
python run.py --task configs/task/train_asdn_debug.yaml
```

smoke test 推理：

```bash
python run.py --task configs/task/predict_asdn_smoke.yaml
```

smoke 输出应为：

```text
results_asdn_smoke/shapenet/smoke/0001/denoised.npy
```

## 训练 Classifier

classifier 用于预测 recoverability factor，是 adaptive ASDN 的提前停止模块。

```bash
python run.py --task configs/task/train_classifier.yaml
```

相关配置：

```text
configs/task/train_classifier.yaml
configs/data/train_classifier.yaml
configs/model/classifier.yaml
configs/system/asdn_classifier.yaml
configs/transform/asdn.yaml
```

默认保存到：

```text
experiments_classifier/<timestamp>/classifier_<epoch>.pkl
```

本分支已经带了一个训练好的参考权重：

```text
experiments_classifier/20260610_203802/classifier_44.pkl
```

如果要继续训练 classifier，可以把 `configs/task/train_classifier.yaml` 的 `load_ckpt` 改成上面的路径。

## 训练 ASDN

基础 ASDN：

```bash
python run.py --task configs/task/train_asdn.yaml
```

使用 classifier44 的 adaptive ASDN：

```bash
python run.py --task configs/task/train_asdn_adaptive_classifier44.yaml
```

相关配置：

```text
configs/task/train_asdn.yaml
configs/task/train_asdn_adaptive_classifier44.yaml
configs/data/train_asdn.yaml
configs/model/asdn.yaml
configs/model/asdn_adaptive.yaml
configs/system/asdn.yaml
configs/system/asdn_classifier44.yaml
configs/transform/asdn.yaml
```

默认训练 800 epoch，checkpoint 保存到：

```text
experiments_asdn/<timestamp>/checkpoint_<epoch>.pkl
experiments_asdn_classifier44/<timestamp>/checkpoint_<epoch>.pkl
```

## 推理和提交

基础 ASDN 推理前，修改 `configs/task/predict_asdn.yaml` 的 `load_ckpt`：

```yaml
load_ckpt: experiments_asdn/<timestamp>/checkpoint_<epoch>.pkl
```

然后运行：

```bash
python run.py --task configs/task/predict_asdn.yaml
```

adaptive ASDN 推理前，修改 `configs/task/predict_asdn_adaptive.yaml` 的 `load_ckpt`：

```yaml
load_ckpt: experiments_asdn_classifier44/<timestamp>/checkpoint_<epoch>.pkl
```

然后运行：

```bash
python run.py --task configs/task/predict_asdn_adaptive.yaml
```

预测输出目录：

```text
results_asdn/shapenet/<synset_id>/<model_id>/denoised.npy
results_asdn_adaptive/shapenet/<synset_id>/<model_id>/denoised.npy
```

每个 `denoised.npy` 必须是 `float32`，shape 为 `(N, 3)`，并且点数和对应的 `noisy.npy` 完全一致。

打包提交示例：

```bash
cd results_asdn_adaptive
zip -r ../result_asdn_adaptive.zip shapenet
```

压缩包结构应为：

```text
result_asdn_adaptive.zip
  shapenet/
    <synset_id>/
      <model_id>/
        denoised.npy
```

## 常用调参位置

训练轮数和学习率：

```text
configs/task/train_asdn.yaml
configs/task/train_asdn_adaptive_classifier44.yaml
```

batch size、worker、训练样本数量：

```text
configs/data/train_asdn.yaml
configs/data/train_classifier.yaml
```

采样、噪声和 patch：

```text
configs/transform/asdn.yaml
```

重点参数：

```text
sample.num_samples
add_noise.noise_std_min
add_noise.noise_std_max
add_noise.noise_type
patch_asdn.patch_size
patch_asdn.num_patches
patch_asdn.patch_ratio
```

模型和推理：

```text
configs/model/asdn.yaml
configs/model/asdn_adaptive.yaml
```

重点参数：

```text
d_out
nsample
stride_list
loss_type
loss_weight_disp
predict_patch_size
predict_seed_k
predict_seed_k_alpha
predict_num_steps
predict_step_scale
classifier_ckpt
```

建议每次只改一到两个变量，并记录配置、checkpoint 路径、推理目录和榜单分数，方便回退和比较。

## 注意事项

- 训练配置里的 `num_workers: 0` 是有意设置，部分 Jittor 环境多 worker 数据加载不稳定。
- `configs/model/asdn_adaptive.yaml` 默认加载本分支自带的 `classifier_44.pkl`。
- `predict_asdn_adaptive_ckpt12.yaml` 是历史实验配置，里面的 checkpoint 路径不一定存在，正式提交前请改成自己的本地 checkpoint。
- Git 只保存代码、配置、README 和 `classifier_44.pkl`；其余实验产物请本地保存或用网盘/服务器路径共享。
