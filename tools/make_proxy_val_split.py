import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random


def read_list(path: Path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def category(entry: str) -> str:
    parts = entry.split("/")
    if len(parts) < 3:
        raise ValueError(f"Unexpected datalist entry: {entry}")
    return parts[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a proxy validation datalist sampled with the public test category distribution."
    )
    parser.add_argument("--train_list", default="datalist/train.txt")
    parser.add_argument("--test_list", default="datalist/test.txt")
    parser.add_argument("--out", default="datalist/proxy_validate.txt")
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    train_entries = read_list(Path(args.train_list))
    test_entries = read_list(Path(args.test_list))
    test_counts = Counter(category(e) for e in test_entries)

    by_cat = defaultdict(list)
    for entry in train_entries:
        by_cat[category(entry)].append(entry)

    rng = random.Random(args.seed)
    selected = []
    remaining = args.size
    total_test = sum(test_counts.values())
    cats = [cat for cat, _ in test_counts.most_common()]

    raw_counts = {cat: args.size * test_counts[cat] / total_test for cat in cats}
    target_counts = {cat: int(raw_counts[cat]) for cat in cats}
    remainders = sorted(cats, key=lambda c: raw_counts[c] - target_counts[c], reverse=True)
    for cat in remainders[: args.size - sum(target_counts.values())]:
        target_counts[cat] += 1

    for cat in cats:
        pool = by_cat.get(cat, [])
        if not pool:
            continue
        rng.shuffle(pool)
        n = min(target_counts[cat], len(pool))
        selected.extend(pool[:n])
        remaining -= n

    if remaining > 0:
        already = set(selected)
        leftovers = [e for e in train_entries if e not in already]
        rng.shuffle(leftovers)
        selected.extend(leftovers[:remaining])

    selected = sorted(selected)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(selected) + "\n", encoding="utf-8")

    print(f"wrote {len(selected)} entries -> {out}")
    for cat, count in Counter(category(e) for e in selected).most_common():
        print(f"{cat} {count}")


if __name__ == "__main__":
    main()
