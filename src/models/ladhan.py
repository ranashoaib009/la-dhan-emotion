import torch
from torch import nn


class LA_DHAN(nn.Module):
    """Dual-level hierarchical BiLSTM with label-aware attention and gated fusion."""

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int = 200,
        word_hidden_dim: int = 128,
        segment_hidden_dim: int = 128,
        dropout: float = 0.3,
        pretrained_embeddings=None,
        pretrained_label_embeddings=None,
        use_label_attention: bool = True,
        use_adaptive_fusion: bool = True,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.use_label_attention = use_label_attention
        self.use_adaptive_fusion = use_adaptive_fusion

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        self.word_lstm = nn.LSTM(
            embedding_dim, word_hidden_dim, batch_first=True, bidirectional=True
        )
        self.word_attention = nn.Linear(word_hidden_dim * 2, 1)
        self.segment_lstm = nn.LSTM(
            word_hidden_dim * 2,
            segment_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        segment_dim = segment_hidden_dim * 2
        self.generic_attention = nn.Linear(segment_dim, 1)
        self.label_embedding_projection = nn.Linear(
            embedding_dim, segment_dim, bias=False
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
        self.gate = nn.Linear(segment_dim * 2, segment_dim)
        self.classifier = nn.Linear(segment_dim, 1)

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
        word_scores = self.word_attention(encoded).squeeze(-1)
        word_scores = word_scores.masked_fill(~flat_mask, -1e4)
        word_weights = torch.softmax(word_scores, dim=1)
        segment_vectors = (encoded * word_weights.unsqueeze(-1)).sum(dim=1)
        segment_vectors = segment_vectors.reshape(batch, max_segments, -1)

        segment_encoded, _ = self.segment_lstm(segment_vectors)

        generic_scores = self.generic_attention(segment_encoded).squeeze(-1)
        generic_scores = generic_scores.masked_fill(~segment_mask.bool(), -1e4)
        generic_weights = torch.softmax(generic_scores, dim=1)
        generic_document = (segment_encoded * generic_weights.unsqueeze(-1)).sum(dim=1)

        logits = []
        label_weights = []
        for label_index, label_embedding in enumerate(self.label_embeddings):
            if not self.use_label_attention:
                fused = generic_document
                label_weights.append(generic_weights)
            else:
                label_embedding = self.label_embedding_projection(label_embedding)
                label_scores = (segment_encoded * label_embedding).sum(dim=-1)
                label_scores = label_scores.masked_fill(~segment_mask.bool(), -1e4)
                weights = torch.softmax(label_scores, dim=1)
                label_weights.append(weights)
                label_document = (segment_encoded * weights.unsqueeze(-1)).sum(dim=1)
                if self.use_adaptive_fusion:
                    gate = torch.sigmoid(
                        self.gate(torch.cat([generic_document, label_document], dim=-1))
                    )
                    fused = gate * generic_document + (1.0 - gate) * label_document
                else:
                    fused = 0.5 * generic_document + 0.5 * label_document
            logits.append(self.classifier(self.dropout(fused)).squeeze(-1))

        return (
            torch.stack(logits, dim=1),
            torch.stack(label_weights, dim=1),
        )
