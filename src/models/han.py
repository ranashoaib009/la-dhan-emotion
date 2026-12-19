import torch
from torch import nn


class TokenAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.project = nn.Linear(hidden_dim, 1)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor):
        weights = torch.softmax(
            self.project(sequence).squeeze(-1).masked_fill(~mask, -1e4), dim=1
        )
        return (sequence * weights.unsqueeze(-1)).sum(dim=1), weights


class HAN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int = 200,
        word_hidden_dim: int = 128,
        segment_hidden_dim: int = 128,
        dropout: float = 0.3,
        pretrained_embeddings=None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        self.word_lstm = nn.LSTM(
            embedding_dim, word_hidden_dim, batch_first=True, bidirectional=True
        )
        self.word_attention = TokenAttention(word_hidden_dim * 2)
        self.segment_lstm = nn.LSTM(
            word_hidden_dim * 2,
            segment_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.segment_attention = TokenAttention(segment_hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(segment_hidden_dim * 2, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        segment_mask: torch.Tensor,
    ):
        batch, max_segments, max_tokens = input_ids.shape
        flat_ids = input_ids.reshape(batch * max_segments, max_tokens)
        flat_mask = attention_mask.reshape(batch * max_segments, max_tokens).bool()
        embedded = self.embedding(flat_ids)
        lengths = flat_mask.sum(dim=1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.word_lstm(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            encoded, batch_first=True, total_length=max_tokens
        )
        segment_vectors, _ = self.word_attention(encoded, flat_mask)
        segment_vectors = segment_vectors.reshape(batch, max_segments, -1)
        segment_encoded, _ = self.segment_lstm(segment_vectors)
        document, segment_weights = self.segment_attention(
            segment_encoded, segment_mask.bool()
        )
        logits = self.classifier(self.dropout(document))
        return logits, segment_weights
