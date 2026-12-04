"""Helpers for reproducible random-number generation."""

import random


def seed_everything(seed: int) -> None:
    """Seed Python and any installed NumPy or PyTorch random generators."""
    random.seed(seed)

    try:
        import numpy
    except ImportError:
        pass
    else:
        numpy.random.seed(seed % (2**32))

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
