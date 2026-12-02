"""Cabeza de atención por etiqueta para Qwen causal; guarda todos sus pesos en score."""
import math
import torch
from torch import nn
from src.qwen_classifier import ArxivQwenForSequenceClassification, last_valid_positions


class LabelAttentionHead(nn.Module):
    def __init__(self, hidden_size, num_labels, initializer_range=.02):
        super().__init__()
        self.query = nn.Parameter(torch.empty(num_labels, hidden_size))
        self.weight = nn.Parameter(torch.empty(num_labels, hidden_size))
        self.bias = nn.Parameter(torch.zeros(num_labels))
        nn.init.normal_(self.query, std=initializer_range)
        nn.init.normal_(self.weight, std=initializer_range)

    def attention_weights(self, hidden, mask):
        last_valid_positions(mask)
        if hidden.shape[:2] != mask.shape:
            raise ValueError('Los estados y la máscara deben describir los mismos tokens')
        scores = torch.einsum('bth,lh->blt', hidden.float(), self.query) / math.sqrt(hidden.shape[-1])
        return scores.masked_fill(~mask[:, None, :].bool(), -torch.inf).softmax(dim=-1)

    def forward(self, hidden, mask):
        hidden = hidden.float()
        weights = self.attention_weights(hidden, mask)
        pooled = torch.einsum('blt,bth->blh', weights, hidden)
        return torch.einsum('blh,lh->bl', pooled, self.weight) + self.bias


class ArxivQwenLabelAttentionForSequenceClassification(ArxivQwenForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        self.score = LabelAttentionHead(config.hidden_size, config.num_labels, config.initializer_range)

    def _init_weights(self, module):
        if isinstance(module, LabelAttentionHead):
            nn.init.normal_(module.query, std=self.config.initializer_range)
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            nn.init.zeros_(module.bias)
        else:
            super()._init_weights(module)

    def classification_logits(self, hidden_states, attention_mask):
        return self.score(hidden_states.float(), attention_mask)
