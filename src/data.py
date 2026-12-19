"""Loading and auditing the simplified GoEmotions dataset."""

from collections import Counter
from pathlib import Path

from datasets import DatasetDict, load_dataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET_NAME = "go_emotions"
DATASET_CONFIG = "simplified"
EXPECTED_SPLIT_SIZES = {"train": 43_410, "validation": 5_426, "test": 5_427}


def load_go_emotions(cache_dir: Path = DATA_DIR / "cache") -> DatasetDict:
    """Download (if needed) and return the simplified GoEmotions splits."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    return load_dataset(DATASET_NAME, DATASET_CONFIG, cache_dir=str(cache_dir))


def get_label_names(dataset: DatasetDict) -> list[str]:
    """Return labels in the dataset's canonical label-id order."""
    label_feature = dataset["train"].features["labels"].feature
    return list(label_feature.names)


def count_labels(dataset: DatasetDict, label_names: list[str]) -> dict[str, int]:
    """Count examples annotated with each label, across all splits."""
    counts: Counter[int] = Counter()
    for split in dataset.values():
        for labels in split["labels"]:
            counts.update(labels)
    return {
        name: counts[label_id]
        for label_id, name in enumerate(label_names)
    }


def split_sizes(dataset: DatasetDict) -> dict[str, int]:
    """Return the number of examples in each split."""
    return {name: len(split) for name, split in dataset.items()}


def audit_dataset(dataset: DatasetDict) -> tuple[dict[str, int], dict[str, int]]:
    """Print split sizes and per-label annotation counts, then return both."""
    sizes = split_sizes(dataset)
    labels = count_labels(dataset, get_label_names(dataset))
    print("Split sizes:")
    for split_name, size in sizes.items():
        expected = EXPECTED_SPLIT_SIZES.get(split_name)
        status = f" (expected {expected})" if expected is not None else ""
        print(f"  {split_name}: {size}{status}")
        if expected is not None and size != expected:
            raise ValueError(
                f"Unexpected {split_name} split size: {size}; expected {expected}"
            )
    print("Label counts (examples with each label):")
    for label, count in labels.items():
        print(f"  {label}: {count}")
    return sizes, labels


def main() -> None:
    dataset = load_go_emotions()
    audit_dataset(dataset)


if __name__ == "__main__":
    main()
