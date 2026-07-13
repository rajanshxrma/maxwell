"""Neural decoders for surface-code syndromes built on MLX.

Two architectures:
- MLPDecoder: feed-forward baseline over the flattened detector vector.
- TransformerDecoder: treats each detector as a token (learned position
  embedding + binary value embedding) with a pooled CLS token for the
  logical flip logit.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


@dataclass(frozen=True)
class ModelConfig:
    arch: str  # "mlp" | "transformer"
    num_detectors: int
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    mlp_hidden: int = 512
    dropout: float = 0.0

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @staticmethod
    def load(path: Path) -> "ModelConfig":
        return ModelConfig(**json.loads(path.read_text()))


class MLPDecoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.num_detectors
        h = config.mlp_hidden
        self.layers = nn.Sequential(
            nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1)
        )

    def __call__(self, detection_events: mx.array) -> mx.array:
        x = detection_events.astype(mx.float32)
        return self.layers(x).squeeze(-1)


class TransformerBlock(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiHeadAttention(d_model, num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.ln1(x)
        h = self.attn(h, h, h)
        if self.dropout is not None:
            h = self.dropout(h)
        x = x + h
        h = self.mlp(self.ln2(x))
        if self.dropout is not None:
            h = self.dropout(h)
        return x + h


class TransformerDecoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dm = config.d_model
        self.value_embedding = nn.Embedding(2, dm)
        self.position_embedding = nn.Embedding(config.num_detectors, dm)
        self.cls_token = mx.zeros((1, 1, dm))
        self.blocks = [
            TransformerBlock(dm, config.num_heads, config.dropout)
            for _ in range(config.num_layers)
        ]
        self.ln_final = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, 1)

    def __call__(self, detection_events: mx.array) -> mx.array:
        batch, num_detectors = detection_events.shape
        positions = mx.arange(num_detectors)
        tokens = self.value_embedding(detection_events.astype(mx.int32))
        tokens = tokens + self.position_embedding(positions)[None, :, :]
        cls = mx.broadcast_to(self.cls_token, (batch, 1, tokens.shape[-1]))
        x = mx.concatenate([cls, tokens], axis=1)
        for block in self.blocks:
            x = block(x)
        pooled = self.ln_final(x[:, 0])
        return self.head(pooled).squeeze(-1)


def build_model(config: ModelConfig) -> nn.Module:
    if config.arch == "mlp":
        return MLPDecoder(config)
    if config.arch == "transformer":
        return TransformerDecoder(config)
    raise ValueError(f"unknown architecture: {config.arch!r}")


def load_model(checkpoint_dir: Path) -> tuple[nn.Module, ModelConfig]:
    """Load a model from a checkpoint directory (config.json + weights.safetensors)."""
    config = ModelConfig.load(checkpoint_dir / "config.json")
    model = build_model(config)
    model.load_weights(str(checkpoint_dir / "weights.safetensors"))
    model.eval()
    return model, config
