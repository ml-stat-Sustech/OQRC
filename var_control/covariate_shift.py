from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image, ImageStat
from torch import Tensor
from torch.utils.data import TensorDataset

from var_control.coco_loader import CocoLoader


def coco_brightness_covariate(
    image_ids: Tensor,
    image_dir: str = "data/coco_2014/val_2k/images",
    cache_file: str = "data/coco_2014/val_2k/brightness_covariate.npz",
) -> Tensor:
    ids = image_ids.detach().cpu().numpy().astype(np.int64)
    cache_path = Path(cache_file)
    if cache_path.exists():
        cached = np.load(cache_path)
        if np.array_equal(cached["image_ids"], ids):
            return torch.from_numpy(cached["brightness"].astype(np.float32))

    filenames = dict(CocoLoader().images())
    values = []
    for image_id in ids.tolist():
        path = Path(image_dir) / filenames[image_id]
        if not path.exists():
            raise FileNotFoundError(f"COCO image required for covariate shift is missing: {path}")
        with Image.open(path) as image:
            image.thumbnail((64, 64))
            rgb = image.convert("RGB")
            values.append(float(np.mean(ImageStat.Stat(rgb).mean)) / 255.0)

    brightness = np.asarray(values, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, image_ids=ids, brightness=brightness)
    return torch.from_numpy(brightness)


def exponential_tilt_weights(covariate: Tensor, strength: float) -> tuple[Tensor, Tensor]:
    if covariate.ndim != 1 or covariate.numel() < 2:
        raise ValueError("covariate must be a one-dimensional tensor with at least two values")
    if strength < 0:
        raise ValueError("shift strength must be non-negative")

    order = torch.argsort(covariate, stable=True)
    ranks = torch.empty_like(covariate, dtype=torch.float64)
    ranks[order] = torch.linspace(-1.0, 1.0, covariate.numel(), dtype=torch.float64)
    source = torch.softmax(-strength * ranks, dim=0)
    target = torch.softmax(strength * ranks, dim=0)
    return source, target


def coco_class_rarity_covariate(labels: Tensor) -> tuple[Tensor, Tensor]:
    if labels.ndim != 2 or labels.numel() == 0:
        raise ValueError("labels must be a non-empty [num_images, num_classes] tensor")
    positives = labels > 0
    class_frequency = positives.double().mean(dim=0)
    class_rarity = -torch.log(class_frequency.clamp_min(1.0 / labels.shape[0]))
    positive_count = positives.sum(dim=1)
    image_rarity = (positives.double() * class_rarity).sum(dim=1) / positive_count.clamp_min(1)
    image_rarity[positive_count == 0] = 0.0
    return image_rarity.float(), class_frequency.float()


def covariate_shift_split_iterator(
    dataset: TensorDataset,
    covariate: Tensor,
    num_trials: int,
    num_calibration: int,
    num_test: int,
    strength: float,
    seed: int,
) -> Iterator[tuple[list[Tensor], list[Tensor]]]:
    n = len(dataset)
    if covariate.numel() != n:
        raise ValueError("dataset and covariate must contain the same number of examples")
    if num_calibration + num_test > n:
        raise ValueError(
            f"requested {num_calibration + num_test} distinct samples from a dataset of size {n}"
        )

    source_weights, target_weights = exponential_tilt_weights(covariate, strength)
    generator = torch.Generator().manual_seed(seed)
    tensors = dataset.tensors
    for _ in range(num_trials):
        calibration_idx = torch.multinomial(
            source_weights, num_calibration, replacement=False, generator=generator
        )
        remaining = torch.ones(n, dtype=torch.bool)
        remaining[calibration_idx] = False
        remaining_idx = torch.nonzero(remaining, as_tuple=False).squeeze(1)
        test_idx_local = torch.multinomial(
            target_weights[remaining_idx], num_test, replacement=False, generator=generator
        )
        test_idx = remaining_idx[test_idx_local]
        yield (
            [tensor[calibration_idx] for tensor in tensors],
            [tensor[test_idx] for tensor in tensors],
        )
