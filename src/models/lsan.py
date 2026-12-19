import torch
from torch import nn

from src.models.flat_bilstm import Attention


class LSAN(nn.Module):
    """Flat LSAN-style label-specific attention baseline."""

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int = 200,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        pretrained_embeddings=None,
        pretrained_label_embeddings=None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.generic_attention = Attention(hidden_dim * 2)
        self.label_embedding_projection = nn.Linear(
            embedding_dim, hidden_dim * 2, bias=False
        )
        if pretrained_label_embeddings is None:
            self.label_embeddings = nn.Parameter(
                torch.randn(num_labels, embedding_dim) / embedding_dim**0.5
            )
        else:
            self.label_embeddings = nn.Parameter(
                torch.as_tensor(pretrained_label_embeddings, dtype=torch.float32)
            )
        self.dropout = nn.Dropout(dropout)
        self.fusion_gate = nn.Linear(hidden_dim * 4, hidden_dim * 2)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        batch_size = input_ids.size(0)
        valid = attention_mask.sum(dim=1) > 0
        if not valid.any():
            return (
                torch.zeros(batch_size, self.label_embeddings.size(0), device=input_ids.device),
                None,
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
        generic_document, _ = self.generic_attention(
            sequence, valid_mask
        )
        valid_logits = []
        for label_index, label_embedding in enumerate(self.label_embeddings):
            label_embedding = self.label_embedding_projection(label_embedding)
            scores = (sequence * label_embedding).sum(dim=-1)
            scores = scores.masked_fill(~valid_mask, -1e4)
            weights = torch.softmax(scores, dim=1)
            label_document = (sequence * weights.unsqueeze(-1)).sum(dim=1)
            gate = torch.sigmoid(
                self.fusion_gate(
                    torch.cat([generic_document, label_document], dim=-1)
                )
            )
            fused = gate * generic_document + (1.0 - gate) * label_document
            valid_logits.append(self.classifier(self.dropout(fused)).squeeze(-1))
        valid_logits = torch.stack(valid_logits, dim=1)
        logits = torch.zeros(
            batch_size, valid_logits.size(1), device=valid_logits.device
        )
        logits[valid] = valid_logits
        return logits, None
