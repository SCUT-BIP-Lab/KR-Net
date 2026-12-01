"""Small helpers shared by the scripts."""

import random

import numpy as np
import torch


def set_random_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(preferred=None):
    if preferred is not None and str(preferred).startswith('cuda') \
            and torch.cuda.is_available():
        return torch.device(preferred)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
