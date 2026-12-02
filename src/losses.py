"""Pérdidas multietiqueta en float32, con estadísticas solo del entrenamiento.

ASL: Ben-Baruch et al., ICCV 2021; implementación Alibaba-MIIL/ASL,
commit 8c9e0bd8d5d450cf19093363fc08aa7244ad4408.
DB: Huang et al., EMNLP 2021; receta Reuters/DBloss de Roche/BalancedLossNLP,
commit 73b840a40f6713a637e1dc29bde65d111c0287b2 (CC BY-NC 4.0,
uso educativo y de investigación no comercial). Implementación funcional de
sus ecuaciones, sin modificar logits de salida ni forzar dispositivos CUDA.
"""
import torch
from torch import nn
from torch.nn import functional as F


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05,
                 eps=1e-8, detach_focal=True):
        super().__init__()
        self.gamma_neg, self.gamma_pos = gamma_neg, gamma_pos
        self.clip, self.eps, self.detach_focal = clip, eps, detach_focal

    def forward(self, logits, labels):
        scores, targets = logits.float(), labels.float()
        positive = scores.sigmoid()
        negative = (1 - positive + self.clip).clamp(max=1)
        log_likelihood = targets * positive.clamp_min(self.eps).log()
        log_likelihood += (1 - targets) * negative.clamp_min(self.eps).log()
        probability_correct = targets * positive + (1 - targets) * negative
        gamma = targets * self.gamma_pos + (1 - targets) * self.gamma_neg
        focal = (1 - probability_correct).clamp_min(0).pow(gamma)
        if self.detach_focal:
            focal = focal.detach()
        # Promedio por fila y etiqueta, como la BCE de la referencia. El código
        # ASL original suma todos los elementos: se verifica esa normalización.
        return -(log_likelihood * focal).mean()


class DistributionBalancedLoss(nn.Module):
    def __init__(self, class_frequency, training_rows, map_alpha=0.1,
                 map_beta=10.0, map_gamma=0.9, focal_alpha=0.5,
                 focal_gamma=2.0, init_bias=0.05, negative_scale=2.0):
        super().__init__()
        frequency = torch.as_tensor(class_frequency, dtype=torch.float32)
        if torch.any(frequency <= 0) or torch.any(frequency >= training_rows):
            raise ValueError("DB requiere positivos y negativos de cada clase en entrenamiento.")
        self.register_buffer("inverse_frequency", frequency.reciprocal())
        self.register_buffer("logit_bias", -(training_rows / frequency - 1).log() * init_bias)
        self.map_alpha, self.map_beta, self.map_gamma = map_alpha, map_beta, map_gamma
        self.focal_alpha, self.focal_gamma = focal_alpha, focal_gamma
        self.negative_scale = negative_scale

    def forward(self, logits, labels):
        scores, targets = logits.float(), labels.float()
        repeat_rate = (targets * self.inverse_frequency).sum(dim=1, keepdim=True).clamp_min(1e-12)
        ratio = self.inverse_frequency[None, :] / repeat_rate
        weights = self.map_alpha + torch.sigmoid(self.map_beta * (ratio - self.map_gamma))
        negative = 1 - targets
        adjusted = (scores + self.logit_bias) * (targets + negative * self.negative_scale)
        weights = weights * (targets + negative / self.negative_scale)
        bce = F.binary_cross_entropy_with_logits(adjusted, targets, reduction="none")
        alpha = targets * self.focal_alpha + negative * (1 - self.focal_alpha)
        return (alpha * (1 - torch.exp(-bce)).pow(self.focal_gamma) * weights * bce).mean()


def make_loss(config, class_frequency, training_rows):
    kind = config["loss_type"]
    parameters = config.get("loss_parameters", {})
    if kind == "asl":
        return AsymmetricLoss(**parameters)
    if kind == "distribution_balanced":
        return DistributionBalancedLoss(class_frequency, training_rows, **parameters)
    raise ValueError(f"Pérdida especial no admitida: {kind}")
