"""ASDN PairedPatchDataset：每 shape 每 epoch 重复采样多个 patch."""

from jittor.dataset import Dataset


class ASDNPatchRepeatDataset(Dataset):
    def __init__(self, base_dataset: Dataset, patches_per_shape: int):
        super().__init__()
        self.base = base_dataset
        self.repeats = max(int(patches_per_shape), 1)

    def __len__(self):
        return len(self.base) * self.repeats

    def __getitem__(self, index):
        return self.base[index % len(self.base)]

    def collate_batch(self, batch):
        return self.base.collate_batch(batch)

    def set_attrs(self, **kwargs):
        return self.base.set_attrs(**kwargs)
