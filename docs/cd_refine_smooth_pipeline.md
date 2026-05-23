# CD Loss 一阶段 + 低噪声二阶段精修 + 平滑后处理流程

这份文档记录当前已经跑通的多阶段点云降噪流程，方便后面复用、改参数和排错。

## 方法核心

当前流程是一个比较保守的级联方法：

1. **一阶段：加入 CD loss 的基础去噪模型**
   - 从一个已经较强的一阶段 checkpoint 继续微调，例如：
     `checkpoints/checkpoint_27.pkl`
   - 训练目标是在原来的逐点位移回归 loss 基础上，加一个 patch 级别的
     Chamfer Distance loss。
   - 目的：改善点云整体分布，提高 CD 分数，而不是只让点贴近表面。

2. **二阶段：低噪声 refine 精修**
   - 输入不是原始 noisy，而是一阶段模型推理出来的 `denoised.npy`。
   - 使用之前已经训练好的低噪声精修模型继续推理。
   - 目的：在一阶段已经去噪的基础上做小幅残差修正。

3. **三阶段：弱 kNN 平滑后处理**
   - 对二阶段输出的 `denoised.npy` 做保守的局部平滑。
   - 当前已验证较好的参数：
     `k=16`，`iterations=1`，`alpha=0.35`，`bilateral_sigma=0.02`。
   - 目的：减小表面厚度，提高 P2S，同时尽量不破坏 CD。

注意区分两个概念：

```text
checkpoint / model = 神经网络权重
.npy result        = 下一阶段要读取的点云文件
```

二阶段不是读取一阶段 checkpoint，而是读取一阶段 checkpoint 推理生成的
`denoised.npy` 点云文件。

## 已知分数记录

目前观察到的榜单分数变化：

```text
52.15  原较强一阶段 checkpoint
57.32  原一阶段 + 低噪声二阶段 refine
60.84  原一阶段 + 低噪声二阶段 refine + smooth alpha=0.25
61.36  原一阶段 + 低噪声二阶段 refine + smooth alpha=0.30
61.82  原一阶段 + 低噪声二阶段 refine + smooth alpha=0.35
60.93  CD-loss 一阶段单独提交
63.46  CD-loss 一阶段 + 低噪声二阶段 refine
64.66  CD-loss 一阶段 + 低噪声二阶段 refine + smooth alpha=0.35
```

所以下一个最自然的组合是：

```text
CD-loss 一阶段 -> 低噪声二阶段 refine -> smooth alpha=0.35
```

目前这条组合已经验证有效：

```text
CD-loss 一阶段 + 低噪声二阶段 refine：
score=63.46
CD_score=49.83
P2S_score=77.10
mean_CD_pred=0.000125
mean_P2S_pred=0.000074

再加 smooth alpha=0.35：
score=64.66
CD_score=48.47
P2S_score=80.85
mean_CD_pred=0.000129
mean_P2S_pred=0.000068
```

这个结果说明：`alpha=0.35` 平滑后总分继续上升，但已经开始用一点 CD 换取更高 P2S。后续平滑实验要重点观察 CD 是否继续下降。

## 第一步：训练 CD Loss 一阶段模型

相关文件：

```text
configs/model/vm_cd.yaml
configs/transform/cd_stage1.yaml
configs/system/cd_checkpoints27.yaml
configs/task/train_cd_checkpoints27.yaml
src/model/vm.py
```

`vm_cd.yaml` 的模型结构必须和要加载的 checkpoint 保持一致。  
当前 `checkpoint_27.pkl` 对应配置大致为：

```yaml
frame_knn: 16
num_train_points: 256
feat_embedding_dim: 256
decoder_hidden_dim: 128
dsm_sigma: 0.01

cd_loss_weight: 0.2
cd_loss_points: 128
```

确认训练配置里加载的是正确 checkpoint：

```yaml
# configs/task/train_cd_checkpoints27.yaml
load_ckpt: checkpoints/checkpoint_27.pkl
```

开始训练：

```bash
python run.py --task configs/task/train_cd_checkpoints27.yaml
```

训练输出目录类似：

```text
experiments_cd_checkpoints27/20260523_132727/checkpoint_10.pkl
```

之前那次训练里，日志显示 `checkpoint_10.pkl` 附近的验证 loss 较低，可以先用它推理。

## 第二步：用 CD Loss 一阶段模型推理原始测试集

修改一阶段推理配置：

```yaml
# configs/task/predict_cd_checkpoints27.yaml
load_ckpt: experiments_cd_checkpoints27/<时间目录>/checkpoint_10.pkl
```

运行：

```bash
python run.py --task configs/task/predict_cd_checkpoints27.yaml
```

输出目录一般是：

```text
results_cd_checkpoints27/
```

由于 writer 会保留输入路径前缀，实际文件可能长这样：

```text
results_cd_checkpoints27/dataset_test_noisy/shapenet/<synset>/<model>/denoised.npy
```

用下面命令查看真实结构：

```bash
find results_cd_checkpoints27 -name denoised.npy | head -20
find results_cd_checkpoints27 -name denoised.npy | wc -l
```

当前 A 榜测试集应该有 `200` 个 `denoised.npy`。

## 第三步：用低噪声二阶段模型精修一阶段输出

相关文件：

```text
configs/data/predict_refine_checkpoints27.yaml
configs/task/predict_refine_checkpoints27.yaml
configs/transform/refine_low_noise.yaml
configs/task/train_refine_checkpoints27.yaml
```

这一步通常**不需要重新训练二阶段模型**。  
直接复用之前已经验证有效的低噪声 refine checkpoint，例如：

```text
experiments_refine_checkpoints27/<时间目录>/checkpoint_14.pkl
```

### 3.1 设置二阶段输入目录

二阶段输入目录必须是 `shapenet` 的上一层。

如果一阶段输出是：

```text
results_cd_checkpoints27/dataset_test_noisy/shapenet/.../denoised.npy
```

那么配置应为：

```yaml
# configs/data/predict_refine_checkpoints27.yaml
input_dataset_dir: ./results_cd_checkpoints27/dataset_test_noisy
data_name: denoised.npy
```

### 3.2 设置二阶段输出目录

为了避免覆盖旧结果，建议给输出取一个独特名字：

```yaml
# configs/task/predict_refine_checkpoints27.yaml
writer:
  __target__: vm
  save_dir: results_cd_stage1_refine
  save_name: denoised
  output_format: npy
```

### 3.3 设置二阶段 checkpoint

```yaml
# configs/task/predict_refine_checkpoints27.yaml
load_ckpt: experiments_refine_checkpoints27/<时间目录>/checkpoint_14.pkl
```

### 3.4 运行前检查输入文件是否完整

```bash
while read p; do
  if [ ! -f "results_cd_checkpoints27/dataset_test_noisy/$p/denoised.npy" ]; then
    echo "$p"
  fi
done < datalist/test.txt > missing_cd_stage1.txt

wc -l missing_cd_stage1.txt
```

理想输出：

```text
0 missing_cd_stage1.txt
```

### 3.5 运行二阶段推理

```bash
python run.py --task configs/task/predict_refine_checkpoints27.yaml
```

检查二阶段输出：

```bash
find results_cd_stage1_refine -name denoised.npy | head -20
find results_cd_stage1_refine -name denoised.npy | wc -l
```

数量也应该是 `200`。

## 第四步：平滑后处理

相关文件：

```text
tools/postprocess_smooth_npy.py
```

平滑脚本的输入目录也必须是 `shapenet` 的上一层。  
先查看二阶段输出实际落在哪里：

```bash
find results_cd_stage1_refine -name denoised.npy | head
```

如果输出类似：

```text
results_cd_stage1_refine/results_cd_checkpoints27/dataset_test_noisy/shapenet/.../denoised.npy
```

那么平滑输入目录就是：

```text
results_cd_stage1_refine/results_cd_checkpoints27/dataset_test_noisy
```

运行当前最好的平滑参数：

```bash
python tools/postprocess_smooth_npy.py \
  --input_dir results_cd_stage1_refine/results_cd_checkpoints27/dataset_test_noisy \
  --output_dir results_cd_stage1_refine_smooth_a035 \
  --k 16 \
  --iterations 1 \
  --alpha 0.35 \
  --bilateral_sigma 0.02 \
  --blend 1.0
```

如果你的二阶段输出直接是：

```text
results_cd_stage1_refine/shapenet/.../denoised.npy
```

那就用：

```bash
python tools/postprocess_smooth_npy.py \
  --input_dir results_cd_stage1_refine \
  --output_dir results_cd_stage1_refine_smooth_a035 \
  --k 16 \
  --iterations 1 \
  --alpha 0.35 \
  --bilateral_sigma 0.02 \
  --blend 1.0
```

检查平滑输出数量：

```bash
find results_cd_stage1_refine_smooth_a035 -name denoised.npy | wc -l
```

应该输出：

```text
200
```

## 第五步：打包提交

最终 zip 内部第一层必须是 `shapenet`。

如果 `results_cd_stage1_refine_smooth_a035` 下面直接有 `shapenet`：

```bash
cd results_cd_stage1_refine_smooth_a035
zip -r ../result_cd_stage1_refine_smooth_a035.zip shapenet
cd ..
```

如果该目录下面不是直接的 `shapenet`，不要急着打包。  
先用：

```bash
find results_cd_stage1_refine_smooth_a035 -name denoised.npy | head
```

找到 `shapenet` 的上一层，然后进入那个目录再打包。

## 常用排错命令

### 查看所有 denoised.npy 的真实位置

```bash
find . -name denoised.npy | head -50
```

### 检查某个 input_dataset_dir 是否正确

例如检查：

```text
results_cd_checkpoints27/dataset_test_noisy
```

可以运行：

```bash
INPUT_DIR=results_cd_checkpoints27/dataset_test_noisy
while read p; do
  if [ ! -f "$INPUT_DIR/$p/denoised.npy" ]; then
    echo "$p"
  fi
done < datalist/test.txt | wc -l
```

输出为 `0` 才说明路径完全正确。

### 可视化某个样本

```bash
python tools/visualize_npy_open3d.py \
  --noisy dataset_test_noisy/shapenet/02691156/121b5c1c81aa77906b153e6e0582b3ac/noisy.npy \
  --denoised results_cd_stage1_refine_smooth_a035/shapenet/02691156/121b5c1c81aa77906b153e6e0582b3ac/denoised.npy \
  --mode side_by_side
```

如果服务器没有图形界面，可以加：

```bash
--save_png preview.png
```

## 后续可尝试方向

比较值得继续实验的方向：

1. **尝试不同 CD-loss 一阶段 checkpoint**
   - `checkpoint_10.pkl`
   - `checkpoint_15.pkl`
   - `checkpoint_16.pkl`

2. **继续搜索平滑参数**
   - `alpha=0.35`
   - `alpha=0.40`
   - `k=24, alpha=0.30`

   当前 `CD-loss 一阶段 + refine` 的结果是：

   ```text
   refine 不平滑：score=63.46, CD=49.83, P2S=77.10
   smooth a035： score=64.66, CD=48.47, P2S=80.85
   ```

   说明 `a035` 增强了 P2S，但 CD 有所下降。后续更值得试的是“保守融合型平滑”，例如：

   ```bash
   python tools/postprocess_smooth_npy.py \
     --input_dir <二阶段输出中 shapenet 的上一层> \
     --output_dir results_cd_stage1_refine_smooth_a040_b075 \
     --k 16 \
     --iterations 1 \
     --alpha 0.40 \
     --bilateral_sigma 0.02 \
     --blend 0.75
   ```

   或者：

   ```bash
   python tools/postprocess_smooth_npy.py \
     --input_dir <二阶段输出中 shapenet 的上一层> \
     --output_dir results_cd_stage1_refine_smooth_a035_b075 \
     --k 16 \
     --iterations 1 \
     --alpha 0.35 \
     --bilateral_sigma 0.02 \
     --blend 0.75
   ```

   `blend < 1.0` 的含义是：

   ```text
   final = 原二阶段结果 * (1 - blend) + 平滑结果 * blend
   ```

   这样可能比完全采用平滑结果更能保住 CD。

3. **尝试不同 CD loss 权重**
   - `cd_loss_weight=0.05`
   - `cd_loss_weight=0.1`
   - `cd_loss_weight=0.2`

4. **训练另一版二阶段低噪声 refine**
   - `noise_std_min=0.0005`
   - `noise_std_max=0.006`

5. **训练更贴合 CD-loss 一阶段的新二阶段 refine**

   目前复用的是旧二阶段 refine 模型，它最初是接在 52.15 的一阶段结果后面的。现在一阶段已经变成 CD-loss 模型，单独就有 60.93，输出分布已经不同。可以考虑从旧二阶段 checkpoint 继续微调一个“适配 CD-loss 一阶段输出”的 refine 模型。

   建议先试低风险配置：

   ```yaml
   noise_std_min: 0.0005
   noise_std_max: 0.006
   lr: 0.00005
   epochs: 5
   ```

   这个实验目标不是重新大幅去噪，而是让二阶段更像“精修器”，减少对 CD 的破坏。

6. **尝试按位移幅度限制平滑或 refine**

   目前 smooth a035 让 P2S 大涨但 CD 小降，说明有些点可能被移动得过多。可以考虑后续增加一个保守后处理：

   ```text
   如果 smooth 后单点位移超过阈值，则只移动到阈值范围内
   ```

   或者用融合参数 `blend=0.5~0.85` 作为简化替代。

目前证据说明，分数提升主要来自三件事叠加：

```text
更关注 CD 的一阶段点云分布
+ 低噪声二阶段残差修正
+ 弱局部平滑降低表面厚度
```

不要贸然使用过强三阶段去噪。过强 refine 或过强平滑可能让 P2S 继续升，但 CD 会掉，最终总分未必更好。

## 当前建议实验顺序

基于 64.66 的结果，后续建议按以下顺序做：

```text
1. smooth a035 + blend=0.75
2. smooth a040 + blend=0.75
3. k=24, alpha=0.30, blend=0.75
4. 重新训练一版更低噪声二阶段 refine：0.0005~0.006
5. 再考虑三阶段 refine
```

优先级最高的是 `blend` 实验，因为它几乎不需要训练，成本低，而且很可能追回一部分 CD。

## 附录：低噪声二阶段 refine 模型是怎么训练出来的

这部分记录之前已经验证有效的“低噪声二阶段模型”的训练来源。这个模型是整个二阶段流程的关键，它不是从零训练的，而是在原来较强的一阶段模型基础上继续微调出来的。

### 训练目标

原始一阶段模型负责处理较大的噪声，例如：

```yaml
noise_std_min: 0.005
noise_std_max: 0.020
```

二阶段 refine 模型的想法是：一阶段已经把大部分噪声去掉了，剩下的是更小的残余噪声，所以二阶段训练时不要再用原始大噪声，而是用更小的噪声范围：

```yaml
noise_std_min: 0.001
noise_std_max: 0.008
```

这样训练出来的模型更像一个“细修模型”，适合吃一阶段输出的 `denoised.npy`，继续做小幅修正。

### 使用的训练配置

训练任务文件：

```text
configs/task/train_refine_checkpoints27.yaml
```

核心配置：

```yaml
mode: train
seed: 43

components:
  data: train
  transform: refine_low_noise
  model: vm
  system: refine_checkpoints27

optimizer:
  __target__: adam
  lr: 0.0002
  weight_decay: 0.0

trainer:
  epochs: 15

load_ckpt: checkpoints/checkpoint_27.pkl
```

注意：仓库里某些旧配置可能写成了：

```yaml
load_ckpt: checkpoints/chekpoints27.pkl
```

这是之前文件名写法不统一造成的。服务器上实际使用时，请以真实存在的 checkpoint 为准，通常是：

```text
checkpoints/checkpoint_27.pkl
```

### 使用的低噪声增强配置

配置文件：

```text
configs/transform/refine_low_noise.yaml
```

核心参数：

```yaml
train_transform:
  augments:
    - __target__: sample
      num_samples: 32768
      num_vertex_samples: 1024

    - __target__: normalize_pc

    - __target__: add_noise
      noise_std_min: 0.001
      noise_std_max: 0.008

    - __target__: linear
      scale: [0.9, 1.1]
      rotate_x_range: [-180, 180]
      rotate_y_range: [-180, 180]
      rotate_z_range: [-180, 180]
      scale_p: 0.3
      rotate_p: 0.5

    - __target__: patch
      patch_size: 1000
      num_patches: 1
      train_cvm_network: False
```

相比原始一阶段训练，它的主要变化是：

```text
噪声范围更小：0.001 ~ 0.008
缩放增强更保守：scale [0.9, 1.1]
学习率较低：0.0002
训练轮数较少：15 epoch
```

### 使用的模型结构

二阶段 refine 模型使用的是原始 `vm` 模型结构，不是 `vm_cd`：

```text
configs/model/vm.yaml
```

当时的结构大致为：

```yaml
frame_knn: 16
num_train_points: 128
feat_embedding_dim: 256
decoder_hidden_dim: 64
dsm_sigma: 0.01
```

所以二阶段 refine checkpoint 需要用 `model: vm` 加载，不要用 `model: vm_cd` 加载。

### 训练命令

```bash
python run.py --task configs/task/train_refine_checkpoints27.yaml
```

训练完成后，checkpoint 会保存到类似：

```text
experiments_refine_checkpoints27/<时间目录>/checkpoint_14.pkl
```

之前用得比较多的是最后一轮或验证 loss 较低的一轮，例如：

```text
checkpoint_14.pkl
```

### 它带来的分数提升

当时的已知结果：

```text
一阶段 checkpoint_27 直接推理：
score=52.15
CD_score=41.18
P2S_score=63.12
mean_CD_pred=0.000145
mean_P2S_pred=0.000097

一阶段 checkpoint_27 + 低噪声二阶段 refine：
score=57.32
CD_score=45.28
P2S_score=69.36
mean_CD_pred=0.000135
mean_P2S_pred=0.000087
```

也就是说，这个二阶段低噪声 refine 模型单独带来了大约：

```text
+5.17 总分
+4.10 CD_score
+6.24 P2S_score
```

这说明低噪声二阶段不只是提升 P2S，也改善了 CD，因此它是一个值得复用的有效模块。

### 如何复用这个二阶段模型

复用时不要重新训练，先直接推理：

```text
新的强一阶段输出目录
  -> 作为 predict_refine_checkpoints27 的 input_dataset_dir
  -> 用 experiments_refine_checkpoints27/<时间目录>/checkpoint_14.pkl 推理
```

例如新的 CD-loss 一阶段输出是：

```text
results_cd_checkpoints27/dataset_test_noisy/shapenet/.../denoised.npy
```

那么二阶段输入配置应该写：

```yaml
input_dataset_dir: ./results_cd_checkpoints27/dataset_test_noisy
data_name: denoised.npy
```

然后运行：

```bash
python run.py --task configs/task/predict_refine_checkpoints27.yaml
```

只有当“旧二阶段模型接到新一阶段输出后效果不好”时，才考虑重新训练一个专门适配新一阶段输出的二阶段 refine 模型。
