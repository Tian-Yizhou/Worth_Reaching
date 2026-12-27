"""Transformer modules for tokenized observations and latent sequences.

A latent state is `slots` vectors of `slot_size`, flattened to one vector of
`latent_size = slots * slot_size` at every interface, so archives of latents, the
planner and the value stay shape-compatible with the MLP path. Modules reshape to
slots inside.

- `TokenEncoder` (E): typed token embeddings, a Transformer encoder over the tokens of
  one observation, then Perceiver-style pooling into the latent slots. Tokens can be
  dropped at random for masked latent prediction.
- `SequencePredictor` (P, and E's JEPA head): a causal decoder over goal, budget,
  history and query tokens; reads the packed predictor features of the MLP path.
- `DiTVelocity` (F): a Diffusion-Transformer velocity field over the query latents,
  modulated by flow time and the context through adaLN-Zero.
- `SlotPool`: attention pooling of a latent's slots into one vector, for heads that
  keep MLPs (option value, executor).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from worth_reaching.data.tokens import tokenizer as make_tokenizer


@dataclass(frozen=True, slots=True)
class TransformerConfig:
    width: int = 128
    depth: int = 2
    heads: int = 4
    slots: int = 4
    token_mask: float = 0.25
    """Share of context tokens dropped from the online encoder's input in masked
    latent prediction; the EMA target always sees every token."""
    predictor_depth: int = 3
    flow_depth: int = 3
    reach_slots: int = 0
    """The first slots form the reach part: they pool the trunk's tokens, detached,
    through their own slot attention, and only the outcome term trains them (its
    latent distance reads them alone); latent prediction and the variance-covariance
    term read the other slots, the free part. 0: one shared pooling, every term on
    the whole latent."""
    entity_pool: bool = False
    """With a reach part: the free slots pool the embedded tokens before any
    cross-token attention, so each object's content does not depend on the others;
    the trunk then serves the reach part alone, on the embeddings detached."""

    def __post_init__(self) -> None:
        if (
            min(self.width, self.depth, self.heads, self.slots) < 1
            or self.width % self.heads
            or not 0 <= self.token_mask < 1
            or min(self.predictor_depth, self.flow_depth) < 1
            or not 0 <= self.reach_slots < self.slots
            or (self.entity_pool and not self.reach_slots)
        ):
            raise ValueError(
                "Invalid Transformer dimensions, token mask or reach part (fewer "
                "reach slots than slots; the entity pooling needs a reach part)"
            )


def blocks(width: int, heads: int, depth: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        width,
        heads,
        4 * width,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


def sinusoid(values: Tensor, width: int) -> Tensor:
    """Sinusoidal embedding of scalars in [0, 1] (flow time, budget fractions)."""
    half = width // 2
    frequencies = torch.exp(
        -math.log(1000.0) * torch.arange(half, device=values.device) / half
    )
    angles = values[..., None] * 1000.0 * frequencies
    return torch.cat((angles.sin(), angles.cos()), -1)


class TokenEmbedding(nn.Module):
    """Project each token type from its own width, add type and index embeddings."""

    def __init__(self, layout, width: int):
        super().__init__()
        self.widths = layout.widths
        self.project = nn.ModuleList(nn.Linear(w, width) for w in self.widths)
        self.kind = nn.Embedding(len(self.widths), width)
        self.index = nn.Parameter(torch.zeros(layout.max_tokens, width))
        nn.init.normal_(self.index, std=0.02)

    def forward(self, features: Tensor, kinds: Tensor) -> Tensor:
        embedded = features.new_zeros((*kinds.shape, self.index.shape[-1]))
        for kind, (width, project) in enumerate(zip(self.widths, self.project)):
            rows = kinds == kind
            if rows.any():
                embedded[rows] = project(features[rows][:, :width])
        return embedded + self.kind(kinds) + self.index


class SlotAttention(nn.Module):
    """Learned queries attend to tokens: a fixed number of output vectors."""

    def __init__(self, queries: int, width: int, heads: int):
        super().__init__()
        # Distinct queries from the start, so the slots do not begin as copies.
        self.queries = nn.Parameter(torch.randn(queries, width))
        self.norm = nn.LayerNorm(width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, tokens: Tensor, padding: Tensor | None = None) -> Tensor:
        queries = self.queries.expand(len(tokens), -1, -1)
        keys = self.norm(tokens)
        pooled = (
            queries
            + self.attend(
                queries, keys, keys, key_padding_mask=padding, need_weights=False
            )[0]
        )
        return pooled + self.mlp(pooled)


class TokenEncoder(nn.Module):
    """Encode flat public observations `[..., D]` into latents `[..., slots * s]`."""

    def __init__(self, tokenizer: str, latent_size: int, config: TransformerConfig):
        super().__init__()
        if latent_size % config.slots:
            raise ValueError("The latent size must divide into the slots")
        self.tokenizer = make_tokenizer(tokenizer)
        self.embed = TokenEmbedding(self.tokenizer.layout, config.width)
        self.blocks = blocks(config.width, config.heads, config.depth)
        self.reach_slots, self.entity_pool = config.reach_slots, config.entity_pool
        self.pool = SlotAttention(
            config.slots - config.reach_slots, config.width, config.heads
        )
        self.norm = nn.LayerNorm(config.width)
        if self.reach_slots:
            self.reach_pool = SlotAttention(
                config.reach_slots, config.width, config.heads
            )
            self.reach_norm = nn.LayerNorm(config.width)
        # Each slot has its own output projection.
        self.out = nn.Parameter(
            torch.randn(config.slots, config.width, latent_size // config.slots)
            * config.width**-0.5
        )

    def forward(self, observations: Tensor, drop: float = 0.0) -> Tensor:
        lead = observations.shape[:-1]
        features, kinds, mask = self.tokenizer(
            observations.reshape(-1, observations.shape[-1])
        )
        if drop and self.training:
            kept = torch.rand(mask.shape, device=mask.device) >= drop
            # Keep at least one real token per observation.
            first = mask.float().argmax(-1, keepdim=True)
            kept.scatter_(-1, first, True)
            mask = mask & kept
        embedded = self.embed(features, kinds)
        return self.encode_tokens(embedded, mask).reshape(*lead, -1)

    def encode_tokens(self, embedded: Tensor, mask: Tensor) -> Tensor:
        """Pool a batch of aligned token embeddings, including composed contexts."""
        if not self.reach_slots:
            tokens = self.blocks(embedded, src_key_padding_mask=~mask)
            pooled = self.norm(self.pool(tokens, ~mask))
        else:
            if self.entity_pool:
                # The trunk, on detached embeddings, is trained through the reach
                # part only.
                free = self.norm(self.pool(embedded, ~mask))
                tokens = self.blocks(embedded.detach(), src_key_padding_mask=~mask)
            else:
                # The trunk is trained through the free part only.
                tokens = self.blocks(embedded, src_key_padding_mask=~mask)
                free = self.norm(self.pool(tokens, ~mask))
                tokens = tokens.detach()
            reach = self.reach_norm(self.reach_pool(tokens, ~mask))
            pooled = torch.cat((reach, free), 1)
        slots = torch.einsum("bkw,kws->bks", pooled, self.out)
        return slots.flatten(1)


class SequencePredictor(nn.Module):
    """Causal Transformer over [goal, budget, history steps, queries] tokens.

    Reads the packed predictor features `[history latents H·L, incoming actions H·A,
    present H, goal latent L, remaining 1, offsets Q]` and returns the mean latent at
    each query offset, `[B, Q, L]`. History steps that precede the episode are masked.
    """

    def __init__(
        self,
        latent_size: int,
        action_size: int,
        history: int,
        queries: int,
        config: TransformerConfig,
        depth: int | None = None,
    ):
        super().__init__()
        self.sizes = (
            history * latent_size,
            history * action_size,
            history,
            latent_size,
            1,
            queries,
        )
        self.history, self.queries = history, queries
        self.latent_size, self.action_size = latent_size, action_size
        width = config.width
        self.step = nn.Linear(latent_size + action_size, width)
        self.goal = nn.Linear(latent_size, width)
        self.budget = nn.Linear(width, width)
        self.query = nn.Linear(width, width)
        self.position = nn.Parameter(torch.zeros(2 + history + queries, width))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = blocks(width, config.heads, depth or config.predictor_depth)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, latent_size))
        length = 2 + history + queries
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool), 1)
        self.register_buffer("causal", causal, persistent=False)

    @property
    def feature_size(self) -> int:
        return sum(self.sizes)

    def unpack(self, features: Tensor) -> tuple[Tensor, ...]:
        latents, actions, present, goal, remaining, offsets = features.split(
            self.sizes, -1
        )
        return (
            latents.reshape(-1, self.history, self.latent_size),
            actions.reshape(-1, self.history, self.action_size),
            present > 0.5,
            goal,
            remaining,
            offsets,
        )

    def tokens(self, features: Tensor) -> tuple[Tensor, Tensor]:
        latents, actions, present, goal, remaining, offsets = self.unpack(features)
        width = self.position.shape[-1]
        sequence = torch.cat(
            (
                self.goal(goal)[:, None],
                self.budget(sinusoid(remaining, width)),
                self.step(torch.cat((latents, actions), -1)),
                self.query(sinusoid(offsets, width)),
            ),
            1,
        )
        padding = torch.cat(
            (
                present.new_zeros((len(present), 2)),
                ~present,
                present.new_zeros((len(present), self.queries)),
            ),
            1,
        )
        return sequence + self.position, padding

    def hidden(self, features: Tensor) -> Tensor:
        sequence, padding = self.tokens(features)
        return self.blocks(sequence, mask=self.causal, src_key_padding_mask=padding)

    def forward(self, features: Tensor) -> Tensor:
        return self.out(self.hidden(features)[:, -self.queries :])


class AdaBlock(nn.Module):
    """DiT block: self-attention and MLP, each modulated and gated by the condition."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(condition)[
            :, None
        ].chunk(6, -1)
        x = self.norm1(tokens) * (1 + scale1) + shift1
        tokens = tokens + gate1 * self.attend(x, x, x, need_weights=False)[0]
        x = self.norm2(tokens) * (1 + scale2) + shift2
        return tokens + gate2 * self.mlp(x)


class DiTVelocity(nn.Module):
    """Velocity of the normalized residual `[B, Q·L]` at flow time `[B, 1]`.

    The condition is the packed predictor features followed by the flattened forecast.
    Each query offset is one token: its noisy residual, its forecast latent and its
    offset. Flow time and a summary of the features modulate every block."""

    def __init__(
        self,
        size: int,
        condition_size: int,
        queries: int,
        config: TransformerConfig,
    ):
        super().__init__()
        self.size, self.queries = size, queries
        self.latent_size = size // queries
        self.feature_size = condition_size - size
        width = config.width
        self.width = width
        self.token = nn.Linear(2 * self.latent_size + width, width)
        self.position = nn.Parameter(torch.zeros(queries, width))
        nn.init.normal_(self.position, std=0.02)
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.context = nn.Sequential(
            nn.Linear(self.feature_size, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(
            AdaBlock(width, config.heads) for _ in range(config.flow_depth)
        )
        self.final_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, self.latent_size)
        for layer in (self.final_modulation[-1], self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, noisy: Tensor, time: Tensor, condition: Tensor) -> Tensor:
        features, forecast = condition.split((self.feature_size, self.size), -1)
        offsets = features[:, -self.queries :]
        shape = (-1, self.queries, self.latent_size)
        tokens = self.token(
            torch.cat(
                (
                    noisy.reshape(shape),
                    forecast.reshape(shape),
                    sinusoid(offsets, self.width),
                ),
                -1,
            )
        )
        tokens = tokens + self.position
        context = self.time(sinusoid(time[:, 0], self.width)) + self.context(features)
        for block in self.blocks:
            tokens = block(tokens, context)
        shift, scale = self.final_modulation(context)[:, None].chunk(2, -1)
        tokens = self.final_norm(tokens) * (1 + scale) + shift
        return self.out(tokens).flatten(1)


class SlotPool(nn.Module):
    """Pool the slots of latents `[..., slots·s]` into vectors `[..., width]`."""

    def __init__(self, latent_size: int, slots: int, width: int, heads: int = 4):
        super().__init__()
        if latent_size % slots:
            raise ValueError("The latent size must divide into the slots")
        self.slots = slots
        self.project = nn.Linear(latent_size // slots, width)
        self.position = nn.Parameter(torch.zeros(slots, width))
        nn.init.normal_(self.position, std=0.02)
        self.pool = SlotAttention(1, width, heads)

    def forward(self, latents: Tensor) -> Tensor:
        lead = latents.shape[:-1]
        slots = latents.reshape(-1, self.slots, latents.shape[-1] // self.slots)
        pooled = self.pool(self.project(slots) + self.position)[:, 0]
        return pooled.reshape(*lead, -1)
