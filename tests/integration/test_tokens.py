import numpy as np
import pytest
import torch

from worth_reaching.data.tokens import tokenizer


def test_scene_tokens_slice_the_state_vector_by_entity():
    scene = tokenizer("scene")
    observation = torch.arange(2 * 3 * 40, dtype=torch.float32).reshape(2, 3, 40)
    features, kinds, mask = scene(observation)
    assert features.shape == (2, 3, 6, 19) and mask.all()
    widths = torch.tensor(scene.layout.widths)[kinds[1, 2]]
    flat = torch.cat([f[:w] for f, w in zip(features[1, 2], widths)])
    torch.testing.assert_close(flat, observation[1, 2])
    with pytest.raises(ValueError):
        scene(torch.zeros(41))


def test_craftax_tokens_hold_cells_items_vitals_and_status():
    from worth_reaching.tasks.craftax.tokens import MAP, OBSERVATION_SIZE

    observation = torch.zeros(OBSERVATION_SIZE)
    observation[MAP + 8] = 0.1  # one iron pickaxe
    observation[MAP + 12] = 0.9  # health
    features, kinds, mask = tokenizer("craftax")(observation)
    assert features.shape == (80, 23) and mask.all()
    assert kinds.bincount().tolist() == [63, 12, 4, 1]
    items = features[kinds == 1]
    assert items[8, 8] == 1 and items[8, 12] == pytest.approx(0.1)
    assert features[kinds == 2][0, 4] == pytest.approx(0.9)


def test_babyai_bot_reaches_its_goal_observation_through_the_tokenizer():
    pytest.importorskip("minigrid")
    from worth_reaching.tasks.babyai.collection import demonstrate
    from worth_reaching.tasks.babyai.environment import BabyAI, reached

    observations, actions, success = demonstrate("keycorridor", 3, noise=0.25)
    assert success and len(observations) == len(actions) + 1
    goal, _ = BabyAI("keycorridor").goal(3)
    hits = reached(observations, goal[None])
    assert hits[-1] and not hits[0]
    features, kinds, mask = tokenizer("babyai")(torch.from_numpy(observations))
    assert features.shape == (len(observations), 50, 22)
    # Every visible cell has exactly one object, color and state.
    cells = features[mask & (kinds == 0)][:, :20]
    np.testing.assert_array_equal(cells.sum(1).numpy(), 3)
    assert (mask & (kinds == 1)).sum(1).eq(1).all()


def test_cube_double_tokens_hold_the_arm_and_each_cube():
    cube = tokenizer("cube-double")
    observation = torch.arange(2 * 37, dtype=torch.float32).reshape(2, 37)
    features, kinds, mask = cube(observation)
    assert features.shape == (2, 3, 19) and mask.all()
    assert kinds[0].tolist() == [0, 1, 1]
    torch.testing.assert_close(features[1, 2, :9], observation[1, 28:])


def test_indexed_cube_double_tokens_carry_each_cube_index():
    cube = tokenizer("cube-double-indexed")
    observation = torch.arange(2 * 37, dtype=torch.float32).reshape(2, 37)
    features, kinds, mask = cube(observation)
    assert features.shape == (2, 3, 19) and mask.all()
    assert kinds[0].tolist() == [0, 1, 1]
    torch.testing.assert_close(features[1, 2, :9], observation[1, 28:])
    torch.testing.assert_close(features[:, 1:, 9:11], torch.eye(2).expand(2, 2, 2))
