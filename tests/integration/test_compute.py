import json
import os
import sys
from unittest.mock import patch

import pytest

from worth_reaching.compute import ComputeConfig


@pytest.fixture(autouse=True)
def _restore_training_platform(monkeypatch):
    """`apply` sets these in the process; restore them so later tests in the same
    worker keep the CPU platform the test session selected."""
    for name in ("WR_TRAINING_PLATFORM", "WR_TRAINING_GPU_COUNT"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
        if not os.environ[name]:
            monkeypatch.delenv(name)


def test_gpu_allowlist_keeps_the_launchers_visibility(tmp_path, monkeypatch):
    path = tmp_path / "compute.toml"
    path.write_text('[compute]\nplatform = "gpu"\ngpus = [1, 0]\n', encoding="utf-8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-one,GPU-two")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("WR_COMPUTE_CONFIG", str(path))
    ComputeConfig.load(None).apply()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-two,GPU-one"
    assert os.environ["JAX_PLATFORMS"] == "cuda"
    with pytest.raises(ValueError, match="visible devices"):
        ComputeConfig("gpu", (2,)).apply()


def test_auto_uses_cpu_when_the_launcher_hides_all_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    ComputeConfig().apply()
    assert os.environ["JAX_PLATFORMS"] == "cpu"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_lightning_batch_padding_preserves_the_sampled_global_batch():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    from worth_reaching.models.training import RandomBatches, UpdateBatches

    data = torch.arange(13)
    sample = RandomBatches((data,), 5, (7,))
    (reference,), single_mask = UpdateBatches(sample, 4, 0, 1)[3]
    shards = [UpdateBatches(sample, 4, rank, 3)[3] for rank in range(3)]
    values = torch.stack([batch[0] for batch, _ in shards], dim=1).flatten()
    mask = torch.stack([valid for _, valid in shards], dim=1).flatten()
    assert single_mask.all()
    assert torch.equal(reference, values[mask])
    assert mask.tolist() == [True, True, True, True, True, False]


def test_devices_reports_lightning_by_default(tmp_path, monkeypatch, capsys):
    from worth_reaching import cli

    pytest.importorskip("lightning")
    config = tmp_path / "cpu.toml"
    config.write_text('[compute]\nplatform = "cpu"\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["wr", "--compute-config", str(config), "devices"])
    with patch.dict(os.environ):
        cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["framework"] == "pytorch-lightning"
    assert result["backend"] == "cpu"
    assert result["device_count"] == 1
