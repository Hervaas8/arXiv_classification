"""Qwen multietiqueta: último token válido según máscara y cabeza FP32.

La clase debe usarse también al recargar el adaptador. No usa prompts de chat,
generación ni etiquetas expresadas como texto.
"""
import torch
from torch.nn import functional as F
from transformers import Qwen3ForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutputWithPast


def last_valid_positions(attention_mask):
    if attention_mask.ndim != 2 or not torch.all(attention_mask.bool().any(dim=1)):
        raise ValueError("Cada ejemplo necesita al menos un token válido")
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    return positions.expand_as(attention_mask).masked_fill(~attention_mask.bool(), -1).max(dim=1).values


class ArxivQwenForSequenceClassification(Qwen3ForSequenceClassification):
    def classification_logits(self, hidden_states, attention_mask):
        positions = last_valid_positions(attention_mask)
        batch_indices = torch.arange(positions.shape[0], device=positions.device)
        return self.score(hidden_states[batch_indices, positions].float())

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, labels=None,
                use_cache=False, return_dict=True, **kwargs):
        if attention_mask is None:
            raise ValueError("El pooling requiere attention_mask explícita")
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            inputs_embeds=inputs_embeds, use_cache=use_cache,
            return_dict=True, **kwargs,
        )
        # Desactivar autocast: convertir logits después de una operación BF16
        # no equivaldría a calcular la cabeza realmente en FP32.
        with torch.autocast(device_type=outputs.last_hidden_state.device.type, enabled=False):
            logits = self.classification_logits(outputs.last_hidden_state, attention_mask)
            loss = None if labels is None else F.binary_cross_entropy_with_logits(logits, labels.float())
        if not return_dict:
            raise ValueError("Este pipeline usa return_dict=True")
        return SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )


def prepare_lora(base, config):
    from peft import LoraConfig, TaskType, get_peft_model
    base.score.float()
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=config["rank"], lora_alpha=config["alpha"],
        lora_dropout=config["lora_dropout"], target_modules=config["target_modules"],
        bias="none", modules_to_save=["score"],
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Verificar las capas entrenables evita incluir por accidente pesos base.
    for name, parameter in model.named_parameters():
        expected = "lora_" in name or ".score.modules_to_save." in name
        if parameter.requires_grad != expected:
            raise AssertionError(f"Estado entrenable inesperado: {name}")
    return model


def optimizer_groups(model, config):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        kind = "head" if ".score.modules_to_save." in name else "lora"
        decay = parameter.ndim > 1 and not name.endswith("bias")
        groups.setdefault((kind, decay), []).append(parameter)
    return [{"params": parameters, "lr": config[f"{kind}_learning_rate"],
             "weight_decay": config["weight_decay"] if decay else 0.0,
             "group_name": f"{kind}_{'decay' if decay else 'no_decay'}"}
            for (kind, decay), parameters in groups.items()]
