"""Augmentation levels of the study, applied jointly to an image and (optionally) annotation masks.

Geometric ops act on images and masks with identical parameters; photometric ops act on the image only.
Parameters mirror pretrain_ssl.image_transform exactly (L1 = 'safe', L2 = 'moderate', L3 = 'standard').
"""
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

LEVELS = ["L0", "L1", "L2", "L3"]
LEVEL_COND = {"L0": "none", "L1": "safe", "L2": "moderate", "L3": "standard"}


class Gamma(T.Transform):
    """Exposure change x -> x**g on images only (masks untouched)."""
    def __init__(self, lo, hi):
        super().__init__()
        self.lo, self.hi = lo, hi

    def make_params(self, flat_inputs):
        return {"g": torch.empty(1).uniform_(self.lo, self.hi).item()}

    def transform(self, inpt, params):
        if isinstance(inpt, tv_tensors.Image):
            return tv_tensors.wrap(inpt.clamp(0, 1) ** params["g"], like=inpt)
        return inpt

    # torchvision < 0.25 names
    _get_params = make_params
    _transform = transform


OPS = ["rot10", "rot20", "crop80", "crop40", "crop20", "flip", "gamma", "jit04", "jit08", "blur1", "blur2"]


def op_transform(op, size=128):
    """One operation of the level recipes, always applied (p=1), parameters as in the levels."""
    return {"rot10": lambda: T.RandomRotation(10), "rot20": lambda: T.RandomRotation(20),
            "crop80": lambda: T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            "crop40": lambda: T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(3 / 4, 4 / 3), antialias=True),
            "crop20": lambda: T.RandomResizedCrop(size, scale=(0.2, 1.0), antialias=True),
            "flip": lambda: T.RandomHorizontalFlip(p=1.0), "gamma": lambda: Gamma(0.9, 1.1),
            "jit04": lambda: T.ColorJitter(brightness=0.4, contrast=0.4),
            "jit08": lambda: T.ColorJitter(brightness=0.8, contrast=0.8),
            "blur1": lambda: T.GaussianBlur(9, sigma=(0.1, 1.0)),
            "blur2": lambda: T.GaussianBlur(9, sigma=(0.1, 2.0))}[op]()


def level_transform(level, size=128):
    if level in OPS:
        return op_transform(level, size)
    if level == "L0":
        return T.Identity()
    if level == "L1":
        return T.Compose([T.RandomRotation(10),
                          T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
                          Gamma(0.9, 1.1)])
    if level == "L2":
        return T.Compose([T.RandomRotation(20),
                          T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(3 / 4, 4 / 3), antialias=True),
                          T.RandomHorizontalFlip(),
                          T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
                          T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 1.0))], p=0.3)])
    if level == "L3":
        return T.Compose([T.RandomResizedCrop(size, scale=(0.2, 1.0), antialias=True),
                          T.RandomHorizontalFlip(),
                          T.RandomApply([T.ColorJitter(brightness=0.8, contrast=0.8)], p=0.8),
                          T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=0.5)])
    raise ValueError(level)


def apply(tf, x, masks=()):
    """x: [1,H,W] float in [0,1]; masks: list of [1,H,W] {0,1}. Returns (x', [masks'])."""
    out = tf(tv_tensors.Image(x), *[tv_tensors.Mask(m) for m in masks])
    if not masks:
        return out, []
    return out[0], list(out[1:])
