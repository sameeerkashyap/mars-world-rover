"""Load the fixed, recording-level splits from RLRoverLab."""

import hashlib
from pathlib import Path

import numpy as np
import torch


DATASET = Path(__file__).with_name("recordings.npz")
SHA256 = "56c85551224b2d5b8b18a5973f1f75405c79c3fc87fe0daa065369f774c97f2e"


def load_data(device):
    with DATASET.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected recordings.npz checksum. Restore the dataset from Git.")
        file.seek(0)
        with np.load(file, allow_pickle=False) as data:
            return {
                split: tuple(torch.from_numpy(data[f"{split}_{key}"]).to(device)
                             for key in ("commands", "heights", "motion"))
                for split in ("train", "validation", "mars", "debug")
            }
