"""Tokenize OGBench Scene state observations into robot and object tokens.

The state observation of OGBench Scene concatenates, in order: arm proprioception
(joint positions and velocities, effector position, yaw cosine and sine, gripper
opening and contact; 19 features), the cube's position, quaternion and yaw cosine and
sine (9), per button its one-hot state, position and velocity (4), and the drawer and
window positions and velocities (2 each): 40 features, six tokens. Tokenizing slices
that public vector, so existing archives need no re-collection. Cube Double has the
same proprioception and one cube block per cube: 37 features, three tokens.
"""

from torch import Tensor

from worth_reaching.data.tokens import Tokenizer, TokenLayout, TokenType, pack

PROPRIO, CUBE, BUTTON, SLIDE = 19, 9, 4, 2
CUBES, BUTTONS = 1, 2


class SceneTokenizer(Tokenizer):
    observation_size = PROPRIO + CUBE * CUBES + BUTTON * BUTTONS + 2 * SLIDE
    layout = TokenLayout(
        (
            TokenType("proprio", PROPRIO),
            TokenType("cube", CUBE),
            TokenType("button", BUTTON),
            TokenType("drawer", SLIDE),
            TokenType("window", SLIDE),
        ),
        max_tokens=1 + CUBES + BUTTONS + 2,
    )

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.check(observations)
        lead = observations.shape[:-1]

        def take(start: int, count: int, width: int) -> Tensor:
            return observations[..., start : start + count * width].reshape(
                *lead, count, width
            )

        buttons = PROPRIO + CUBE * CUBES
        slides = buttons + BUTTON * BUTTONS
        return pack(
            self.layout,
            [
                ("proprio", take(0, 1, PROPRIO), None),
                ("cube", take(PROPRIO, CUBES, CUBE), None),
                ("button", take(buttons, BUTTONS, BUTTON), None),
                ("drawer", take(slides, 1, SLIDE), None),
                ("window", take(slides + SLIDE, 1, SLIDE), None),
            ],
        )


class CubeDoubleTokenizer(Tokenizer):
    observation_size = PROPRIO + CUBE * 2
    layout = TokenLayout(
        (TokenType("proprio", PROPRIO), TokenType("cube", CUBE)), max_tokens=3
    )

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.check(observations)
        lead = observations.shape[:-1]
        return pack(
            self.layout,
            [
                ("proprio", observations[..., None, :PROPRIO], None),
                ("cube", observations[..., PROPRIO:].reshape(*lead, 2, CUBE), None),
            ],
        )
