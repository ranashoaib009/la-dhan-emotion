import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.project = nn.Linear(hidden_size, 1)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor):
        scores = self.project(sequence).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        return (sequence * weights.unsqueeze(-1)).sum(dim=1), weights


class FlatBiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int = 200,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        pretrained_embeddings=None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.attention = Attention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        batch_size = input_ids.size(0)
        valid = attention_mask.sum(dim=1) > 0
        if not valid.any():
            device = input_ids.device
            document = torch.zeros(
                batch_size, self.classifier.in_features, device=device
            )
            logits = self.classifier(self.dropout(document))
            return logits, torch.zeros(
                batch_size, input_ids.size(1), device=device
            )
        valid_ids = input_ids[valid]
        valid_mask = attention_mask[valid].bool()
        embedded = self.embedding(valid_ids)
        lengths = valid_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        sequence, _ = self.lstm(packed)
        sequence, _ = nn.utils.rnn.pad_packed_sequence(
            sequence, batch_first=True, total_length=valid_ids.size(1)
        )
        document, weights = self.attention(sequence, valid_mask)
        full_document = torch.zeros(
            batch_size, document.size(1), device=document.device
        )
        full_weights = torch.zeros(
            batch_size, input_ids.size(1), device=weights.device
        )
        full_document[valid] = document
        full_weights[valid] = weights
        logits = self.classifier(self.dropout(full_document))
        return logits, full_weights
