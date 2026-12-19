"""Loading and auditing the simplified GoEmotions dataset."""

from collections import Counter
from itertools import combinations
from math import ceil
from pathlib import Path
from statistics import mean, median

import pandas as pd
from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value, load_dataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET_NAME = "google-research-datasets/go_emotions"
DATASET_CONFIG = "simplified"
EXPECTED_SPLIT_SIZES = {"train": 43_410, "validation": 5_426, "test": 5_427}
AUDIT_WINDOW_SIZES = (32, 50)


def load_go_emotions(cache_dir: Path = DATA_DIR / "cache") -> DatasetDict:
    """Download (if needed) and return the simplified GoEmotions splits."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    return load_dataset(DATASET_NAME, DATASET_CONFIG, cache_dir=str(cache_dir))


def load_local_go_emotions(data_dir: Path = DATA_DIR) -> DatasetDict:
    """Load the uploaded simplified GoEmotions Parquet files locally."""
    label_names = [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval",
        "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
        "joy", "love", "nervousness", "optimism", "pride", "realization",
        "relief", "remorse", "sadness", "surprise", "neutral",
    ]
    filenames = {
        "train": "train-00000-of-00001_1.parquet",
        "validation": "validation-00000-of-00001.parquet",
        "test": "test-00000-of-00001.parquet",
    }
    features = Features({
        "text": Value("string"),
        "labels": Sequence(ClassLabel(names=label_names)),
        "id": Value("string"),
    })
    splits = {}
    for split_name, filename in filenames.items():
        parquet_path = data_dir / filename
        if not parquet_path.is_file():
            raise FileNotFoundError(
                f"Missing local GoEmotions {split_name} Parquet: {parquet_path}"
            )
        frame = pd.read_parquet(parquet_path, columns=["text", "labels", "id"])
        splits[split_name] = Dataset.from_pandas(
            frame, features=features, preserve_index=False
        )
    dataset = DatasetDict(splits)
    audit_dataset(dataset)
    return dataset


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


def count_label_cooccurrences(
    dataset: DatasetDict, label_names: list[str]
) -> dict[tuple[str, str], int]:
    """Count examples containing each pair of labels."""
    counts: Counter[tuple[str, str]] = Counter()
    for split in dataset.values():
        for labels in split["labels"]:
            names = sorted({label_names[label_id] for label_id in labels})
            counts.update(combinations(names, 2))
    return dict(counts)


def summarize_text_structure(
    dataset: DatasetDict, window_sizes: tuple[int, ...] = AUDIT_WINDOW_SIZES
) -> dict[str, float | int | dict[int, int]]:
    """Summarize whitespace-token lengths and fixed-window segment counts."""
    token_counts = [
        len(text.split())
        for split in dataset.values()
        for text in split["text"]
    ]
    if not token_counts:
        raise ValueError("Cannot audit text structure for an empty dataset")
    if any(size < 1 for size in window_sizes):
        raise ValueError("Segment window sizes must be positive")

    ordered = sorted(token_counts)
    p90_index = ceil(0.9 * len(ordered)) - 1
    summary: dict[str, float | int | dict[int, int]] = {
        "mean_tokens": mean(token_counts),
        "median_tokens": median(token_counts),
        "p90_tokens": ordered[p90_index],
        "max_tokens": ordered[-1],
    }
    for window_size in window_sizes:
        segment_counts = Counter(
            ceil(token_count / window_size) for token_count in token_counts
        )
        summary[f"segments_{window_size}"] = dict(sorted(segment_counts.items()))
        summary[f"k1_rate_{window_size}"] = (
            segment_counts.get(1, 0) / len(token_counts)
        )
    return summary


def audit_dataset(dataset: DatasetDict) -> tuple[dict[str, int], dict[str, int]]:
    """Print dataset, co-occurrence, and text-structure audits."""
    sizes = split_sizes(dataset)
    label_names = get_label_names(dataset)
    labels = count_labels(dataset, label_names)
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
    cooccurrences = count_label_cooccurrences(dataset, label_names)
    print("Most frequent co-occurring label pairs:")
    for (first, second), count in sorted(
        cooccurrences.items(), key=lambda item: (-item[1], item[0])
    )[:10]:
        print(f"  {first} + {second}: {count}")
    text_structure = summarize_text_structure(dataset)
    print("Text structure (whitespace-tokenized):")
    print(
        "  tokens per comment: "
        f"mean={text_structure['mean_tokens']:.2f}, "
        f"median={text_structure['median_tokens']:.1f}, "
        f"p90={text_structure['p90_tokens']}, "
        f"max={text_structure['max_tokens']}"
    )
    for window_size in AUDIT_WINDOW_SIZES:
        distribution = text_structure[f"segments_{window_size}"]
        print(
            f"  {window_size}-word windows: K distribution={distribution}; "
            f"K=1 rate={text_structure[f'k1_rate_{window_size}']:.4%}"
        )
    return sizes, labels


def main() -> None:
    dataset = load_local_go_emotions(DATA_DIR)
    audit_dataset(dataset)


if __name__ == "__main__":
    main()
