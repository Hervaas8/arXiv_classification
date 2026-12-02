"""Ablación de mean pooling para Qwen; conserva intacto el clasificador congelado."""
import torch

from src.qwen_classifier import ArxivQwenForSequenceClassification, last_valid_positions


def masked_mean(hidden_states, attention_mask):
    last_valid_positions(attention_mask)  # Validar dimensiones y al menos un token válido.
    if hidden_states.shape[:2] != attention_mask.shape:
        raise ValueError("La máscara y los estados deben describir los mismos tokens")
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden_states.float() * mask).sum(dim=1) / mask.sum(dim=1)


class ArxivQwenMeanForSequenceClassification(ArxivQwenForSequenceClassification):
    def classification_logits(self, hidden_states, attention_mask):
        return self.score(masked_mean(hidden_states, attention_mask))
