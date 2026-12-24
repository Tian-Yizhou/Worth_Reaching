"""Tokenize flat public observations into typed entity tokens.

Archives, windows and the replay of attempts keep each observation as the task's flat
public vector, so existing archives and loaders stay valid. A tokenizer is a pure,
parameter-free function of that vector: it returns features `[..., N, F]` padded to
the widest token type, the type of every token `[..., N]` and a mask of real tokens
`[..., N]`. The model's token embedder projects each type from its own width, so the
padding columns carry nothing. Tokenizers run inside the encoder, on its device.

Tokenizers are registered by name, so a saved configuration can rebuild its encoder.
Task modules are imported only when their tokenizer is requested.
"""

from dataclasses import dataclass
from importlib import import_module

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class TokenType:
    name: str
    width: int


@dataclass(frozen=True, slots=True)
class TokenLayout:
    """Token types of a task and the most tokens one observation holds."""

    types: tuple[TokenType, ...]
    max_tokens: int

    def __post_init__(self) -> None:
        if not self.types or self.max_tokens < 1:
            raise ValueError("A token layout needs types and at least one token")
        if len({t.name for t in self.types}) != len(self.types):
            raise ValueError("Token type names must be unique")

    @property
    def feature_size(self) -> int:
        return max(t.width for t in self.types)

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(t.width for t in self.types)

    def kind(self, name: str) -> int:
        return next(i for i, t in enumerate(self.types) if t.name == name)


class Tokenizer(nn.Module):
    """Base class: `observation_size`, `layout`, and `forward(flat) -> tokens`."""

    observation_size: int
    layout: TokenLayout
    standardize: bool = True
    """Whether the flat observation is standardized by archive statistics before
    tokenizing. Tokenizers that decode categorical codes need the raw values."""

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        raise NotImplementedError

    def check(self, observations: Tensor) -> None:
        if observations.shape[-1] != self.observation_size:
            raise ValueError(
                f"{type(self).__name__} expects {self.observation_size} features, "
                f"got {tuple(observations.shape)}"
            )


def pack(
    layout: TokenLayout, parts: list[tuple[str, Tensor, Tensor | None]]
) -> tuple[Tensor, Tensor, Tensor]:
    """Pad named groups `(type, values [..., n, width], mask [..., n] or None)`."""
    features, kinds, masks = [], [], []
    for name, values, mask in parts:
        kind = layout.kind(name)
        width = layout.types[kind].width
        if values.shape[-1] != width:
            raise ValueError(f"Token type {name} has width {width}, got {values.shape}")
        pad = layout.feature_size - width
        features.append(nn.functional.pad(values, (0, pad)))
        lead = values.shape[:-1]
        kinds.append(torch.full(lead, kind, dtype=torch.long, device=values.device))
        masks.append(
            torch.ones(lead, dtype=torch.bool, device=values.device)
            if mask is None
            else mask
        )
    features = torch.cat(features, -2)
    if features.shape[-2] != layout.max_tokens:
        raise ValueError(
            f"Expected {layout.max_tokens} tokens, got {features.shape[-2]}"
        )
    return features, torch.cat(kinds, -1), torch.cat(masks, -1)


def one_hot_tokens(count: int, values: Tensor) -> Tensor:
    """One token per entry of `values [..., count]`: its identity and its value."""
    identity = torch.eye(count, dtype=values.dtype, device=values.device)
    identity = identity.expand(*values.shape[:-1], count, count)
    return torch.cat((identity, values[..., None]), -1)


TOKENIZERS = {
    "scene": ("worth_reaching.tasks.ogbench_manipulation.tokens", "SceneTokenizer"),
    "cube-double": (
        "worth_reaching.tasks.ogbench_manipulation.tokens",
        "CubeDoubleTokenizer",
    ),
    "cube-double-indexed": (
        "worth_reaching.tasks.ogbench_manipulation.tokens",
        "CubeDoubleIndexedTokenizer",
    ),
    "babyai": ("worth_reaching.tasks.babyai.tokens", "BabyAITokenizer"),
    "craftax": ("worth_reaching.tasks.craftax.tokens", "CraftaxTokenizer"),
}


def tokenizer(name: str) -> Tokenizer:
    if name not in TOKENIZERS:
        raise ValueError(f"Unknown tokenizer {name}; choose from {sorted(TOKENIZERS)}")
    module, cls = TOKENIZERS[name]
    return getattr(import_module(module), cls)()
