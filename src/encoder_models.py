"""Pooling y tasas por capa, compartidos por notebook, smoke e inferencia."""
import re
import inspect

import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, BertForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput


class PooledBertClassifier(BertForSequenceClassification):
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                position_ids=None, head_mask=None, inputs_embeds=None, labels=None,
                output_attentions=None, output_hidden_states=None, return_dict=None):
        pooling = self.config.arxiv_pooling
        need_layers = pooling in {"mean_last4", "cls_last4"}
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=token_type_ids, position_ids=position_ids,
                            head_mask=head_mask, inputs_embeds=inputs_embeds,
                            output_attentions=output_attentions,
                            output_hidden_states=need_layers or output_hidden_states,
                            return_dict=True)
        states = (torch.stack(outputs.hidden_states[-4:]).mean(0) if need_layers
                  else outputs.last_hidden_state)
        if pooling.startswith("mean"):
            mask = (torch.ones_like(states[:, :, :1]) if attention_mask is None
                    else attention_mask.unsqueeze(-1).to(states.dtype))
            vector = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
        else:
            vector = states[:, 0]
        # Same pretrained dense+tanh pooler and classifier parameterization.
        vector = self.bert.pooler.activation(self.bert.pooler.dense(vector))
        logits = self.classifier(self.dropout(vector))
        loss = None if labels is None else F.binary_cross_entropy_with_logits(logits.float(), labels.float())
        result = SequenceClassifierOutput(loss=loss, logits=logits,
                                         hidden_states=outputs.hidden_states if output_hidden_states else None,
                                         attentions=outputs.attentions)
        return result.to_tuple() if return_dict is False else result


def make_classifier(experiment, labels, source=None, **kwargs):
    pooling = experiment.get("pooling", "cls")
    if pooling not in {"cls", "mean", "mean_last4", "cls_last4"}:
        raise ValueError(f"Pooling desconocido: {pooling}")
    source = source or experiment.get("initial_model_path") or experiment["model_name"]
    model_class = AutoModelForSequenceClassification if pooling == "cls" else PooledBertClassifier
    model_options = dict(experiment.get("model_kwargs", {}))
    model_options.update(kwargs)
    model = model_class.from_pretrained(
        source, num_labels=len(labels), problem_type="multi_label_classification",
        id2label=dict(enumerate(labels)), label2id={label: i for i, label in enumerate(labels)},
        **model_options)
    if pooling != "cls":
        if model.config.model_type != "bert":
            raise ValueError("Las variantes de pooling de esta tanda requieren BERT/SciBERT")
        model.config.arxiv_pooling = pooling
    return model


def variant_trainer_class(base_class, experiment):
    decay = float(experiment.get("layer_lr_decay", 1.0))
    if not 0 < decay <= 1:
        raise ValueError("layer_lr_decay debe estar en (0,1]")
    if decay == 1:
        return base_class

    class LayerRateTrainer(base_class):
        def create_optimizer(self):
            if self.optimizer is not None:
                return self.optimizer
            super().create_optimizer()
            original = self.optimizer
            if not isinstance(original, torch.optim.AdamW):
                raise ValueError("Esta variante se ha validado con AdamW")
            names = {id(p): n for n, p in self.model.named_parameters()}
            depth = self.model.config.num_hidden_layers
            new_groups = []
            for original_group in original.param_groups:
                groups = {}
                for parameter in original_group["params"]:
                    name = names[id(parameter)]
                    match = re.match(r"bert.encoder.layer\.(\d+)\.", name)
                    exponent = depth if name.startswith("bert.embeddings.") else (
                        depth - 1 - int(match.group(1)) if match else 0)
                    factor = decay ** exponent
                    if factor not in groups:
                        groups[factor] = {k: v for k, v in original_group.items() if k != "params"}
                        groups[factor].update(params=[], lr=original_group["lr"] * factor)
                    groups[factor]["params"].append(parameter)
                new_groups.extend(groups.values())
            accepted = inspect.signature(type(original)).parameters
            defaults = {key: value for key, value in original.defaults.items() if key in accepted}
            self.optimizer = type(original)(new_groups, **defaults)
            return self.optimizer
    return LayerRateTrainer
