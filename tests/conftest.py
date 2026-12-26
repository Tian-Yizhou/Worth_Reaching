"""Run tiny models on one CPU thread unless the caller specifies otherwise."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
