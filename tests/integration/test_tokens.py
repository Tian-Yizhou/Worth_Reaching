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
