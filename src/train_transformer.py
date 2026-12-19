import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.losses import asymmetric_loss
from src.metrics import compute_metrics
from src.seed import seed_everything


LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]


class ParquetEmotionDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=128):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        encoded = self.tokenizer(
            row["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        targets = torch.zeros(len(LABEL_NAMES), dtype=torch.float32)
        targets[list(row["labels"])] = 1
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": targets,
        }


def find_threshold(y_true, y_prob):
    best = (0.5, -1)
    for threshold in np.arange(0.05, 0.96, 0.01):
        metrics = compute_metrics(y_true, y_prob >= threshold, LABEL_NAMES)
        if metrics["macro_f1"] > best[1]:
            best = (float(threshold), metrics["macro_f1"])
    return best[0]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    truth, logits_list = [], []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        truth.append(batch["labels"].numpy())
        logits_list.append(logits.cpu().numpy())
    return np.vstack(truth), np.vstack(logits_list)


def probabilities_from_logits(logits):
    logits = np.clip(logits, -80, 80)
    return 1.0 / (1.0 + np.exp(-logits))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--loss", choices=("bce", "asl"), default="bce")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--gamma-neg", type=float, default=4.0)
    parser.add_argument("--gamma-pos", type=float, default=1.0)
    parser.add_argument("--asl-clip", type=float, default=0.05)
    parser.add_argument("--data-dir", default="/kaggle/working/goemotions")
    parser.add_argument("--output-dir", default="/kaggle/working/results")
    args = parser.parse_args()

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

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_NAMES),
        problem_type="multi_label_classification",
    ).to(device)
    train_loader = DataLoader(
        ParquetEmotionDataset(train_frame, tokenizer),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        ParquetEmotionDataset(validation_frame, tokenizer),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        ParquetEmotionDataset(test_frame, tokenizer),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_score = -1
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            targets = batch["labels"].to(device)
            if args.loss == "asl":
                loss = asymmetric_loss(
                    logits,
                    targets,
                    args.gamma_neg,
                    args.gamma_pos,
                    args.asl_clip,
                )
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        y_true, y_logits = predict(model, validation_loader, device)
        y_prob = probabilities_from_logits(y_logits)
        threshold = find_threshold(y_true, y_prob)
        y_pred = y_prob >= threshold
        metrics = compute_metrics(y_true, y_pred, LABEL_NAMES)
        print(
            f"epoch={epoch + 1} validation_macro_f1="
            f"{metrics['macro_f1']:.6f} threshold={threshold:.2f}"
        )
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_state = {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_state)
    y_true_validation, y_logits_validation = predict(
        model, validation_loader, device
    )
    y_prob_validation = probabilities_from_logits(y_logits_validation)
    threshold = find_threshold(y_true_validation, y_prob_validation)
    y_true_test, y_logits_test = predict(model, test_loader, device)
    y_prob_test = probabilities_from_logits(y_logits_test)
    y_pred_test = y_prob_test >= threshold
    y_pred_validation = y_prob_validation >= threshold

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "test_logits.npy", y_logits_test)
    np.save(output_dir / "test_predictions.npy", y_pred_test.astype(np.int8))
    np.save(output_dir / "test_y_true.npy", y_true_test)
    np.save(output_dir / "validation_logits.npy", y_logits_validation)
    np.save(output_dir / "validation_predictions.npy", y_pred_validation.astype(np.int8))
    pd.DataFrame(y_pred_test.astype(np.int8), columns=LABEL_NAMES).to_csv(
        output_dir / "test_predictions.csv", index=False
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(
            compute_metrics(y_true_test, y_pred_test, LABEL_NAMES),
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "validation_metrics.json").write_text(
        json.dumps(
            compute_metrics(
                y_true_validation, y_pred_validation, LABEL_NAMES
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "threshold.json").write_text(
        json.dumps({"global_threshold": threshold}),
        encoding="utf-8",
    )
    model.save_pretrained(output_dir / "model")
    tokenizer.save_pretrained(output_dir / "model")
    run_log = output_dir.parent / "run_log.csv"
    row = {
        "model": args.model_name,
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
        "validation_macro_f1": compute_metrics(
            y_true_validation, y_pred_validation, LABEL_NAMES
        )["macro_f1"],
        "test_macro_f1": compute_metrics(
            y_true_test, y_pred_test, LABEL_NAMES
        )["macro_f1"],
        "prediction_path": str(output_dir / "test_predictions.npy"),
    }
    pd.DataFrame([row]).to_csv(
        run_log, mode="a", header=not run_log.exists(), index=False
    )


if __name__ == "__main__":
    main()
