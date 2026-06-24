# 点云降噪赛题 Baseline

## 环境安装
```bash
# 安装计图
conda create -n jittor python=3.9 -y
conda activate jittor
conda install -c conda-forge gcc=10 gxx=10 -y # 确保gcc、g++版本不高于10
conda install -c conda-forge libgomp -y # 确保OpenMP runtime存在

# 安装依赖
python -m pip install -r requirements.txt
pip install jittor numpy trimesh scipy omegaconf point-cloud-utils
```

## 数据准备
1. 将训练数据 `dataset_train.tar.gz` 解压到本目录下：
   ```bash
   tar xzf dataset_train.tar.gz
   ```
   解压后目录：`dataset_train/shapenet/<synset_id>/<model_id>/models/model_normalized.obj`

2. 将测试数据 `dataset_test_noisy.zip` 解压到本目录下：
   ```bash
   unzip dataset_test_noisy.zip
   ```
   解压后目录：`dataset_test_noisy/shapenet/<synset_id>/<model_id>/noisy.npy`

## 训练
```bash
python run.py --task configs/task/train_vm.yaml
```

### 增强版 StraightPCF

增强版训练使用在线混合 Gaussian / large Gaussian / Laplacian /
anisotropic 噪声、局部密度扰动、旋转缩放，以及面向 CD/P2S 的辅助损失：

```bash
conda activate jittor
python run.py --task configs/task/train_straightpcf.yaml
```

默认仍从 OBJ 在线采样，以获得最大的采样多样性。如果 OBJ 加载成为瓶颈，可选地预采样
clean 点云（训练时仍会重新排列、增强和加噪）：

```bash
python tools/presample_clean.py \
  --dataset-root /root/shared-nvme/dataset_train \
  --datalist datalist/train.txt \
  --workers 8
python tools/presample_clean.py \
  --dataset-root /root/shared-nvme/dataset_train \
  --datalist datalist/validate.txt \
  --workers 8
python run.py --task configs/task/train_straightpcf_cached.yaml
```

StraightPCF 推理配置默认执行一次完整去噪和一次较弱精修。若推理预算严格，可在
`configs/model/straightpcf.yaml` 中改为：

```yaml
predict_stage_scales: [1.0]
predict_stage_iterations: [2]
```
训练权重保存在 `experiments/` 目录下。

## 推理（生成提交文件）
修改 `configs/task/predict_straightpcf.yaml` 中的 `load_ckpt` 为你的最佳权重路径，然后运行：
```bash
python run.py --task configs/task/predict_straightpcf.yaml
```
降噪结果保存在 `results/dataset_test_noisy/` 目录下，格式为 `.npy` (float32, shape (N,3))。

## 打包提交
```bash
cd results/dataset_test_noisy
zip -r ../../result.zip shapenet/
```

## 提交格式
每个测试样本一个 `denoised.npy`，目录结构与测试集一致，打包为 `result.zip`：
```
result.zip
  shapenet/
    <synset_id>/
      <model_id>/
        denoised.npy    # np.float32, shape (N, 3)
```

## 本地评测（需要 GT 数据，仅组委会持有）
```bash
python evaluate.py \
    --pred_dir ./results/dataset_test_noisy \
    --gt_dir ./test_gt \
    --noisy_dir ./dataset_test_noisy \
    --mesh_dir ./dataset_train \
    --workers 8
```
