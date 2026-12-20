import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.losses import asymmetric_loss
from src.metrics import compute_metrics
from src.models.flat_bilstm import FlatBiLSTMAttention
from src.models.han import HAN
from src.models.ladhan import LA_DHAN
from src.models.lsan import LSAN
from src.seed import seed_everything


LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]


def split_segments(text: str, max_tokens: int = 32):
    pieces = [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", text.strip()) if piece.strip()]
    if not pieces:
        pieces = [text.strip()]
    segments = []
    for piece in pieces:
        words = piece.split()
        segments.extend(
            words[index:index + max_tokens]
            for index in range(0, len(words), max_tokens)
        )
    return segments or [["[UNK]"]]


class GoEmotionsDataset(Dataset):
    def __init__(self, frame, vocab, max_segments=8, max_tokens=32):
        self.frame = frame.reset_index(drop=True)
        self.vocab = vocab
        self.max_segments = max_segments
        self.max_tokens = max_tokens

    def __len__(self):
        return len(self.frame)

    def encode_segments(self, text):
        segment_ids = np.zeros((self.max_segments, self.max_tokens), dtype=np.int64)
        segment_mask = np.zeros(self.max_segments, dtype=np.int64)
        attention_mask = np.zeros((self.max_segments, self.max_tokens), dtype=np.int64)
        segments = split_segments(text)
        for segment_index, words in enumerate(segments[:self.max_segments]):
            segment_mask[segment_index] = 1
            for token_index, word in enumerate(words[:self.max_tokens]):
                segment_ids[segment_index, token_index] = self.vocab.get(
                    word.lower().strip(".,!?;:'\"()[]{}"), 1
                )
                attention_mask[segment_index, token_index] = 1
        return segment_ids, attention_mask, segment_mask

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        segment_ids, attention_mask, segment_mask = self.encode_segments(row["text"])
        labels = np.zeros(len(LABEL_NAMES), dtype=np.float32)
        labels[list(row["labels"])] = 1
        return {
            "input_ids": torch.from_numpy(segment_ids),
            "attention_mask": torch.from_numpy(attention_mask),
            "segment_mask": torch.from_numpy(segment_mask),
            "labels": torch.from_numpy(labels),
        }


def build_vocab(frame, max_vocab=30000):
    counter = {}
    for text in frame["text"]:
        for word in re.findall(r"\b[\w'-]+\b", text.lower()):
            counter[word] = counter.get(word, 0) + 1
    ordered = sorted(counter, key=lambda word: (-counter[word], word))
    vocab = {"[PAD]": 0, "[UNK]": 1}
    for word in ordered[:max_vocab - 2]:
        vocab[word] = len(vocab)
    return vocab


def load_glove_embeddings(path, vocab, label_names, cache_dir, embedding_dim=200):
    glove_path = Path(path)
    if not glove_path.is_file():
        raise FileNotFoundError(f"GloVe embeddings not found: {glove_path}")
    glove_stat = glove_path.stat()
    vocabulary_digest = hashlib.sha256(
        json.dumps(
            {
                "vocab": list(vocab.items()),
                "glove": str(glove_path.resolve()),
                "size": glove_stat.st_size,
                "mtime": glove_stat.st_mtime_ns,
            },
            separators=(",", ":"),
        ).encode()
    ).hexdigest()[:16]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"glove_{vocabulary_digest}_{embedding_dim}.npz"
    if cache_path.exists():
        cached = np.load(cache_path)
        return cached["embeddings"], cached["label_vectors"]

    rng = np.random.default_rng(0)
    embeddings = rng.normal(
        0.0, 0.1, size=(len(vocab), embedding_dim)
    ).astype(np.float32)
    embeddings[0] = 0.0
    wanted = set(vocab)
    wanted.update(label_names)
    found = set()
    label_vectors = {}

    with glove_path.open(encoding="utf-8", errors="replace") as glove_file:
        for line in glove_file:
            parts = line.rstrip().split()
            if len(parts) != embedding_dim + 1:
                continue
            token = parts[0]
            if token not in wanted:
                continue
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue
            if token in vocab:
                embeddings[vocab[token]] = vector
            if token in label_names:
                label_vectors[token] = vector
            found.add(token)

    missing_labels = [label for label in label_names if label not in found]
    if missing_labels:
        raise ValueError(
            "GloVe file is missing vectors for emotion labels: "
            + ", ".join(missing_labels)
        )
    label_vectors = np.stack([label_vectors[label] for label in label_names])
    print(
        f"Loaded GloVe vectors for {len(found & set(vocab)):,}/{len(vocab):,} "
        f"vocabulary items and all {len(label_names)} label names."
    )
    np.savez_compressed(
        cache_path, embeddings=embeddings, label_vectors=label_vectors
    )
    return embeddings, label_vectors


def flat_input_ids(batch):
    input_ids = batch["input_ids"].reshape(batch["input_ids"].size(0), -1)
    attention_mask = batch["attention_mask"].reshape(
        batch["attention_mask"].size(0), -1
    )
    compact_ids = torch.zeros_like(input_ids)
    compact_mask = torch.zeros_like(attention_mask)
    rows, columns = attention_mask.bool().nonzero(as_tuple=True)
    compact_columns = attention_mask.cumsum(dim=1)[rows, columns] - 1
    compact_ids[rows, compact_columns] = input_ids[rows, columns]
    compact_mask[rows, compact_columns] = 1
    return compact_ids, compact_mask


def bce_loss(logits, targets):
    return nn.functional.binary_cross_entropy_with_logits(logits, targets)


def find_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_f1 = -1
    for threshold_index in range(1, 100):
        threshold = threshold_index / 100
        y_pred = probabilities >= threshold
        score = compute_metrics(y_true, y_pred, LABEL_NAMES)["macro_f1"]
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold
    return best_threshold


@torch.no_grad()
def predict(model, loader, device, model_type):
    model.eval()
    truth, logits_list = [], []
    for batch in loader:
        labels = batch["labels"].numpy()
        if model_type in ("flat_bilstm", "lsan"):
            input_ids, mask = flat_input_ids(batch)
            logits, _ = model(input_ids.to(device), mask.to(device))
        else:
            logits, _ = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                batch["segment_mask"].to(device),
            )
        truth.append(labels)
        logits_list.append(logits.cpu().numpy())
    return (
        np.vstack(truth),
        np.vstack(logits_list),
    )


def probabilities_from_logits(logits):
    logits = np.clip(logits, -80, 80)
    return 1.0 / (1.0 + np.exp(-logits))


def save_predictions(output_dir, split, y_logits, threshold):
    output_dir.mkdir(parents=True, exist_ok=True)
    y_prob = probabilities_from_logits(y_logits)
    y_pred = (y_prob >= threshold).astype(np.int8)
    np.save(output_dir / f"{split}_logits.npy", y_logits)
    np.save(output_dir / f"{split}_predictions.npy", y_pred)
    pd.DataFrame(y_pred, columns=LABEL_NAMES).to_csv(
        output_dir / f"{split}_predictions.csv", index=False
    )
    return y_pred


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    train_frame = pd.read_parquet(
        data_dir / "train-00000-of-00001_1.parquet",
        columns=["text", "labels"],
    )
    validation_frame = pd.read_parquet(
        data_dir / "validation-00000-of-00001.parquet",
        columns=["text", "labels"],
    )
    test_frame = pd.read_parquet(
        data_dir / "test-00000-of-00001.parquet",
        columns=["text", "labels"],
    )
    if args.max_train_examples is not None:
        train_frame = train_frame.iloc[:args.max_train_examples]
    if args.max_validation_examples is not None:
        validation_frame = validation_frame.iloc[:args.max_validation_examples]
    if args.max_test_examples is not None:
        test_frame = test_frame.iloc[:args.max_test_examples]
    vocab = build_vocab(train_frame)
    train_data = GoEmotionsDataset(train_frame, vocab)
    validation_data = GoEmotionsDataset(validation_frame, vocab)
    test_data = GoEmotionsDataset(test_frame, vocab)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    train_eval_loader = None
    if args.report_train_metrics:
        train_eval_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    validation_loader = DataLoader(
        validation_data, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )

    pretrained, pretrained_labels = load_glove_embeddings(
        args.glove_path,
        vocab,
        LABEL_NAMES,
        data_dir / ".cache",
    )

    if args.model == "flat_bilstm":
        model = FlatBiLSTMAttention(
            len(vocab), len(LABEL_NAMES),
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            pretrained_embeddings=pretrained,
        )
    elif args.model == "han":
        model = HAN(
            len(vocab), len(LABEL_NAMES),
            word_hidden_dim=args.hidden_dim,
            segment_hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            pretrained_embeddings=pretrained,
        )
    elif args.model == "lsan":
        model = LSAN(
            len(vocab), len(LABEL_NAMES),
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            pretrained_embeddings=pretrained,
            pretrained_label_embeddings=pretrained_labels,
        )
    elif args.model == "la_dhan":
        model = LA_DHAN(
            len(vocab),
            len(LABEL_NAMES),
            word_hidden_dim=args.hidden_dim,
            segment_hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            use_label_attention=args.use_label_attention,
            use_adaptive_fusion=args.use_adaptive_fusion,
            pretrained_embeddings=pretrained,
            pretrained_label_embeddings=pretrained_labels,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_macro_f1 = -1
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            if args.model in ("flat_bilstm", "lsan"):
                input_ids, mask = flat_input_ids(batch)
                logits, _ = model(input_ids.to(device), mask.to(device))
            else:
                logits, _ = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["segment_mask"].to(device),
                )
            loss = (
                asymmetric_loss(
                    logits, labels, args.gamma_neg, args.gamma_pos, args.asl_clip
                )
                if args.loss == "asl"
                else bce_loss(logits, labels)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        y_true, y_logits = predict(model, validation_loader, device, args.model)
        y_prob = probabilities_from_logits(y_logits)
        threshold = find_threshold(y_true, y_prob)
        y_pred = y_prob >= threshold
        validation_metrics = compute_metrics(y_true, y_pred, LABEL_NAMES)
        print(
            f"epoch={epoch + 1} loss={loss.item():.4f} "
            f"validation_macro_f1={validation_metrics['macro_f1']:.6f}"
        )
        if train_eval_loader is not None:
            train_truth, train_logits = predict(
                model, train_eval_loader, device, args.model
            )
            train_probabilities = probabilities_from_logits(train_logits)
            train_threshold = find_threshold(train_truth, train_probabilities)
            train_metrics = compute_metrics(
                train_truth,
                train_probabilities >= train_threshold,
                LABEL_NAMES,
            )
            print(
                f"epoch={epoch + 1} train_macro_f1="
                f"{train_metrics['macro_f1']:.6f} "
                f"train_threshold={train_threshold:.2f}"
            )
        if validation_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = validation_metrics["macro_f1"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    y_true_validation, y_logits_validation = predict(
        model, validation_loader, device, args.model
    )
    y_prob_validation = probabilities_from_logits(y_logits_validation)
    threshold = find_threshold(y_true_validation, y_prob_validation)
    validation_pred = save_predictions(
        Path(args.output_dir), "validation",
        y_logits_validation, threshold,
    )
    validation_metrics = compute_metrics(
        y_true_validation, validation_pred, LABEL_NAMES
    )
    output_dir = Path(args.output_dir)
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "threshold.json").write_text(
        json.dumps({"global_threshold": threshold}), encoding="utf-8"
    )
    torch.save(model.state_dict(), output_dir / "model.pt")
    test_metrics = None
    if not args.skip_test_evaluation:
        y_true_test, y_logits_test = predict(
            model, test_loader, device, args.model
        )
        test_pred = save_predictions(
            output_dir, "test", y_logits_test, threshold
        )
        np.save(output_dir / "test_y_true.npy", y_true_test)
        test_metrics = compute_metrics(y_true_test, test_pred, LABEL_NAMES)
        (output_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2), encoding="utf-8"
        )
    run_log = output_dir.parent / "run_log.csv"
    row = {
        "model": args.model,
        "seed": args.seed,
        "config": json.dumps({
            "loss": args.loss,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "threshold": threshold,
            "gamma_neg": args.gamma_neg,
            "gamma_pos": args.gamma_pos,
            "asl_clip": args.asl_clip,
        }, sort_keys=True),
        "validation_macro_f1": validation_metrics["macro_f1"],
        "test_macro_f1": (
            test_metrics["macro_f1"] if test_metrics is not None else ""
        ),
        "prediction_path": (
            str(output_dir / "test_predictions.npy")
            if test_metrics is not None
            else ""
        ),
    }
    pd.DataFrame([row]).to_csv(
        run_log, mode="a", header=not run_log.exists(), index=False
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--loss", choices=("bce", "asl"), default="bce")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--glove-path", required=True)
    parser.add_argument("--max-train-examples", type=int)
    parser.add_argument("--max-validation-examples", type=int)
    parser.add_argument("--max-test-examples", type=int)
    parser.add_argument("--skip-test-evaluation", action="store_true")
    parser.add_argument("--report-train-metrics", action="store_true")
    parser.add_argument("--gamma-neg", dest="gamma_neg", type=float, default=4.0)
    parser.add_argument("--gamma-pos", dest="gamma_pos", type=float, default=1.0)
    parser.add_argument("--asl-clip", dest="asl_clip", type=float, default=0.05)
    parser.add_argument("--use-label-attention", action="store_true")
    parser.add_argument("--use-adaptive-fusion", action="store_true")
    parser.add_argument("--data-dir", default="/kaggle/working/goemotions")
    parser.add_argument("--output-dir", default="/kaggle/working/results")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
