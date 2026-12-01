"""Tokenize BabyAI's egocentric view: one token per visible cell plus the heading.

The flat public observation is the 7×7×3 MiniGrid view code (object, color, door
state per cell; row-major over x, y, channel) followed by the heading (0 to 3): 148
values. A cell token holds one-hot object, color and state and the cell's position
relative to the agent, which stands at the bottom middle of its view. Cells the agent
cannot see are masked. The carried object appears in the agent's own cell.
"""

import torch
from torch import Tensor, nn

from worth_reaching.data.tokens import Tokenizer, TokenLayout, TokenType, pack

VIEW = 7
OBJECTS, COLORS, STATES, HEADINGS = 11, 6, 3, 4
CELL = OBJECTS + COLORS + STATES + 2
UNSEEN = 0
OBSERVATION_SIZE = VIEW * VIEW * 3 + 1


class BabyAITokenizer(Tokenizer):
    observation_size = OBSERVATION_SIZE
    standardize = False
    layout = TokenLayout(
        (TokenType("cell", CELL), TokenType("heading", HEADINGS)),
        max_tokens=VIEW * VIEW + 1,
    )

    def __init__(self) -> None:
        super().__init__()
        x, y = torch.meshgrid(torch.arange(VIEW), torch.arange(VIEW), indexing="ij")
        position = torch.stack(
            ((x - VIEW // 2) / (VIEW // 2), (VIEW - 1 - y) / (VIEW - 1)), -1
        )
        self.register_buffer("position", position.reshape(-1, 2).float(), False)

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.check(observations)
        lead = observations.shape[:-1]
        codes = observations[..., :-1].round().long().reshape(*lead, VIEW * VIEW, 3)
        one_hot = nn.functional.one_hot
        cells = torch.cat(
            (
                one_hot(codes[..., 0].clamp(0, OBJECTS - 1), OBJECTS),
                one_hot(codes[..., 1].clamp(0, COLORS - 1), COLORS),
                one_hot(codes[..., 2].clamp(0, STATES - 1), STATES),
            ),
            -1,
        ).to(observations.dtype)
        cells = torch.cat(
            (cells, self.position.to(observations).expand(*lead, -1, -1)), -1
        )
        heading = one_hot(observations[..., -1].round().long().clamp(0, 3), HEADINGS)
        return pack(
            self.layout,
            [
                ("cell", cells, codes[..., 0] != UNSEEN),
                ("heading", heading[..., None, :].to(observations.dtype), None),
            ],
        )
