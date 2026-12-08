"""Three fixed seeds; every reported number is mean +/- std over these."""
from __future__ import annotations

import os
import random

import numpy as np

SEEDS = [0, 1, 2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
