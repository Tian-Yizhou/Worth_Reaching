"""Shared test setup.

Tests hide the GPUs unless the shell sets CUDA_VISIBLE_DEVICES: the tiny models here
train faster in one CPU process than spread over every device, and parallel test
workers never compete for one.

The `stage` fixture builds a command-line run once per session, also across
pytest-xdist workers, so that each test of a pipeline can check a single stage."""

import fcntl
import os
import shutil
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def stage(tmp_path_factory, worker_id) -> Callable[[str, Callable[[Path], None]], Path]:
    """`stage(name, build)` returns a directory that `build` filled once per session.

    A failed build leaves no record, so the next test that needs the stage builds it
    again and reports the same failure."""
    root = tmp_path_factory.getbasetemp()
    if worker_id != "master":
        root = root.parent
    root = root / "stages"
    root.mkdir(exist_ok=True)

    def built(name: str, build: Callable[[Path], None]) -> Path:
        path = root / name
        with (root / f"{name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (root / f"{name}.done").exists():
                shutil.rmtree(path, ignore_errors=True)
                path.mkdir()
                build(path)
                (root / f"{name}.done").touch()
        return path

    return built
