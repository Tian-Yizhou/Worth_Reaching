"""Tokenize Craftax-Classic symbolic observations: terrain cells, items and vitals.

The symbolic observation (craftax 1.7.0, `render_craftax_symbolic`) concatenates the
7×9 local map as one-hot blocks (17) and mob flags (4) per cell, the inventory counts
(12, divided by 10), health, food, drink and energy (4, divided by 10), the one-hot
facing direction (4), the light level and whether the player sleeps: 1345 values.
Each map cell becomes a token with its position relative to the player, each item and
each vital a token with its identity and value, and one status token holds direction,
light and sleep: 80 tokens.
"""

import torch
from torch import Tensor

from worth_reaching.data.tokens import (
    Tokenizer,
    TokenLayout,
    TokenType,
    one_hot_tokens,
    pack,
)

ROWS, COLUMNS = 7, 9
BLOCKS, MOBS = 17, 4
ITEMS, VITALS = 12, 4
CELL = BLOCKS + MOBS
MAP = ROWS * COLUMNS * CELL
OBSERVATION_SIZE = MAP + ITEMS + VITALS + 4 + 2


class CraftaxTokenizer(Tokenizer):
    observation_size = OBSERVATION_SIZE
    standardize = False
    layout = TokenLayout(
        (
            TokenType("cell", CELL + 2),
            TokenType("item", ITEMS + 1),
            TokenType("vital", VITALS + 1),
            TokenType("status", 6),
        ),
        max_tokens=ROWS * COLUMNS + ITEMS + VITALS + 1,
    )

    def __init__(self) -> None:
        super().__init__()
        r, c = torch.meshgrid(torch.arange(ROWS), torch.arange(COLUMNS), indexing="ij")
        position = torch.stack((r - ROWS // 2, c - COLUMNS // 2), -1) / (COLUMNS // 2)
        self.register_buffer("position", position.reshape(-1, 2).float(), False)

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.check(observations)
        lead = observations.shape[:-1]
        cells = observations[..., :MAP].reshape(*lead, ROWS * COLUMNS, CELL)
        cells = torch.cat(
            (cells, self.position.to(observations).expand(*lead, -1, -1)), -1
        )
        items = observations[..., MAP : MAP + ITEMS]
        vitals = observations[..., MAP + ITEMS : MAP + ITEMS + VITALS]
        status = observations[..., MAP + ITEMS + VITALS :]
        return pack(
            self.layout,
            [
                ("cell", cells, None),
                ("item", one_hot_tokens(ITEMS, items), None),
                ("vital", one_hot_tokens(VITALS, vitals), None),
                ("status", status[..., None, :], None),
            ],
        )
