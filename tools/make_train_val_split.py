import argparse
from collections import defaultdict
import random
from pathlib import Path


def find_dataset_base(root: Path) -> Path:
    candidates = [
        root,
        root / "dataset_train",
    ]
    for candidate in candidates:
        if (candidate / "shapenet").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find a shapenet directory under {root} or {root / 'dataset_train'}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build train/validate datalist files from existing ShapeNet obj files."
    )
    parser.add_argument("--dataset_root", default="dataset_train")
    parser.add_argument("--out_dir", default="datalist")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional output filename prefix, e.g. split_ -> split_train.txt.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    base = find_dataset_base(dataset_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_paths = sorted(base.glob("shapenet/*/*/models/model_normalized.obj"))
    if not model_paths:
        raise RuntimeError(f"No model_normalized.obj files found under {base}")

    # Datalist entries are relative to the configured input_dataset_dir and do
    # not include the trailing models/model_normalized.obj.
    entries = [
        str(path.parent.parent.relative_to(base)).replace("\\", "/")
        for path in model_paths
    ]

    rng = random.Random(args.seed)
    by_class = defaultdict(list)
    for entry in entries:
        parts = entry.split("/")
        by_class[parts[1]].append(entry)

    train_entries = []
    val_entries = []
    for cls, cls_entries in sorted(by_class.items()):
        rng.shuffle(cls_entries)
        val_count = max(1, int(round(len(cls_entries) * args.val_ratio)))
        val_entries.extend(cls_entries[:val_count])
        train_entries.extend(cls_entries[val_count:])
    train_entries = sorted(train_entries)
    val_entries = sorted(val_entries)

    train_path = out_dir / f"{args.prefix}train.txt"
    val_path = out_dir / f"{args.prefix}validate.txt"
    train_path.write_text("\n".join(train_entries) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(val_entries) + "\n", encoding="utf-8")

    print(f"dataset base: {base}")
    print(f"total models: {len(entries)}")
    print(f"classes: {len(by_class)}")
    print(f"train: {len(train_entries)} -> {train_path}")
    print(f"validate: {len(val_entries)} -> {val_path}")


if __name__ == "__main__":
    main()
