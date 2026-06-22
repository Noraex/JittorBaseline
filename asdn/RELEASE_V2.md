# ASDN Release V2

`release_v2` 用于复现队友提供的 76 分 ASDN 配置。它与原有 ASDN 实验隔离，不覆盖旧配置和 checkpoint。

## 主要差异

- 每个 mesh 采样 32768 个表面点，并额外保留 1024 个 mesh 顶点。
- 使用 `patch` 和 `train_cvm_network: False` 构造训练 patch。
- 保持 `patch_size: 1000`、`num_patches: 1`、训练 batch size 24 和每轮随机样本数 10000。
- classifier 使用 KNN 32、embedding 256 和 Jittor mean EdgeConv 聚合。
- 主网络使用 feature dim 32、nsample 16 和 stride `[4, 3, 2, 1]`。
- 保持当前 `info_cd`，本版本不包含 InfoCD 对照修改。

配置未显式设置 `noise_type`，因此使用当前数据增强代码的默认 Laplace 噪声。若确认参考实现使用其他噪声类型，应在 `configs/transform/asdn_release_v2.yaml` 中显式设置。

## 训练 classifier

```bash
cd /home/dengwx/competition/asdn
CUDA_VISIBLE_DEVICES=1 python run.py --task configs/task/train_classifier_release_v2.yaml
```

训练完成后，在 `configs/model/asdn_release_v2.yaml` 中将：

```yaml
classifier_ckpt: experiments_classifier_release_v2/RUN_ID/classifier_82.pkl
```

替换为实际 checkpoint 路径。参考配置使用 epoch 82，也可以根据验证指标选择更好的 checkpoint。

## 训练主网络

```bash
CUDA_VISIBLE_DEVICES=1 python run.py --task configs/task/train_asdn_release_v2.yaml
```

## 推理

在 `configs/task/predict_asdn_release_v2.yaml` 中设置实际主网络 checkpoint，然后执行：

```bash
CUDA_VISIBLE_DEVICES=1 python run.py --task configs/task/predict_asdn_release_v2.yaml
```

结果写入 `results_asdn_release_v2`。
