"""Dual-encoder emotion classifier and its text preprocessing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoTokenizer, DebertaV2Model, RobertaModel

from .config import LABELS, NUM_LABELS

ROBERTA_MODEL = "FacebookAI/roberta-base"
DEBERTA_MODEL = "microsoft/deberta-v3-base"
ENCODER_NAMES = ("roberta", "deberta")


@dataclass
class EmotionOutput:
    coarse_logits: Tensor
    fine_logits: Tensor
    intensity: Tensor


class EmotionTokenizer:
    def __init__(self, roberta: str, deberta: str, max_length: int):
        deberta_path = Path(deberta)
        # SentencePiece on Windows can fail on an absolute path containing non-ASCII characters.
        if os.name == "nt" and deberta_path.is_absolute() and deberta_path.drive == Path.cwd().drive:
            deberta = os.path.relpath(deberta_path)
        self.tokenizers = {
            "roberta": AutoTokenizer.from_pretrained(roberta, use_fast=True),
            "deberta": AutoTokenizer.from_pretrained(
                deberta, use_fast=True, fix_mistral_regex=False
            ),
        }
        self.max_length = max_length

    def __call__(self, texts: list[str]) -> dict:
        inputs, offsets = {}, {}
        for name, tokenizer in self.tokenizers.items():
            batch = tokenizer(
                texts, padding=True, truncation=True, max_length=self.max_length,
                return_offsets_mapping=True, return_tensors="pt",
            )
            offsets[name] = batch.pop("offset_mapping")
            inputs[name] = dict(batch)

        # Align subwords by shared character spans before token-level gating.
        roberta_start, roberta_end = offsets["roberta"].unbind(-1)
        deberta_start, deberta_end = offsets["deberta"].unbind(-1)
        overlap = (
            torch.minimum(roberta_end[:, :, None], deberta_end[:, None, :])
            - torch.maximum(roberta_start[:, :, None], deberta_start[:, None, :])
        ).clamp_min(0).float()

        # Pair start/end markers explicitly because their spans are empty.
        rows = torch.arange(len(texts))
        roberta_end_token = inputs["roberta"]["attention_mask"].sum(dim=1) - 1
        deberta_end_token = inputs["deberta"]["attention_mask"].sum(dim=1) - 1
        overlap[:, 0, 0] = 1
        overlap[rows, roberta_end_token, deberta_end_token] = 1
        coverage = overlap.sum(dim=-1, keepdim=True)
        return {**inputs, "alignment": overlap / coverage.clamp_min(1)}


class LayerFusion(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.context = nn.LSTM(width, width // 2, batch_first=True, bidirectional=True)
        self.score = nn.Linear(2 * (width // 2), 1, bias=False)

    def forward(self, hidden_states: tuple[Tensor, ...]) -> Tensor:
        # Each token has a sequence of Transformer layers, excluding embeddings.
        layers = torch.stack(hidden_states[1:], dim=2)
        batch_size, token_count, layer_count, width = layers.shape
        layer_sequences = layers.reshape(batch_size * token_count, layer_count, width)
        with torch.autocast(device_type=layers.device.type, enabled=False):
            context, _ = self.context(layer_sequences.float())
        weights = self.score(context).softmax(dim=1)
        return (weights * layer_sequences).sum(dim=1).reshape(batch_size, token_count, width)


class DualEncoderEmotion(nn.Module):
    def __init__(self, roberta: nn.Module, deberta: nn.Module):
        super().__init__()
        self.encoders = nn.ModuleDict({"roberta": roberta, "deberta": deberta})
        width = roberta.config.hidden_size
        if deberta.config.hidden_size != width:
            raise ValueError("Both encoders must have the same hidden size")

        self.layer_fusion = nn.ModuleDict({name: LayerFusion(width) for name in ENCODER_NAMES})
        self.gate = nn.Linear(2 * width, width)
        self.coarse_head = self._head(width, 3)
        self.intensity_head = self._head(width, 1)
        self.guidance = nn.Linear(4, width)
        self.fine_head = self._head(width, NUM_LABELS)

    @staticmethod
    def _head(width: int, outputs: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, outputs)
        )

    def forward(self, roberta: dict, deberta: dict, alignment: Tensor) -> EmotionOutput:
        roberta_states = self.encoders["roberta"](**roberta, output_hidden_states=True)
        deberta_states = self.encoders["deberta"](**deberta, output_hidden_states=True)
        a = self.layer_fusion["roberta"](roberta_states.hidden_states)
        b = self.layer_fusion["deberta"](deberta_states.hidden_states)
        aligned_b = torch.bmm(alignment.to(b.dtype), b)
        gate = self.gate(torch.cat((a, aligned_b), dim=-1)).sigmoid()
        fused = gate * a + (1 - gate) * aligned_b
        fused = torch.where(alignment.any(dim=-1, keepdim=True), fused, a)

        mask = roberta["attention_mask"].unsqueeze(-1)
        pooled = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        coarse = self.coarse_head(pooled)
        intensity = self.intensity_head(pooled)
        guidance = self.guidance(torch.cat((coarse, intensity), dim=-1)).sigmoid()
        fine = self.fine_head(pooled * guidance)
        return EmotionOutput(coarse, fine, intensity.squeeze(-1))


def load_checkpoint(directory: str | Path) -> tuple[DualEncoderEmotion, EmotionTokenizer]:
    """Restore a trained local model and tokenizer pair for inference."""
    directory = Path(directory)
    config = json.loads((directory / "training_info.json").read_text(encoding="utf-8"))
    if config["labels"] != LABELS:
        raise ValueError("Checkpoint label order differs from the project label order")
    roberta_dir, deberta_dir = (str(directory / name) for name in ENCODER_NAMES)
    model = DualEncoderEmotion(
        RobertaModel(AutoConfig.from_pretrained(roberta_dir), add_pooling_layer=False),
        DebertaV2Model(AutoConfig.from_pretrained(deberta_dir)),
    )
    model.load_state_dict(load_file(directory / "model.safetensors"))
    return model.eval(), EmotionTokenizer(roberta_dir, deberta_dir, max_length=config["max_length"])
