import torch
from torch.utils.data import TensorDataset

from var_control.covariate_shift import (
    coco_class_rarity_covariate,
    covariate_shift_split_iterator,
    exponential_tilt_weights,
)


def test_class_rarity_is_larger_for_rare_classes():
    labels = torch.tensor(
        [[1, 0], [1, 0], [1, 0], [1, 1], [0, 0]], dtype=torch.long
    )
    rarity, frequency = coco_class_rarity_covariate(labels)

    assert frequency[0] > frequency[1]
    assert rarity[3] > rarity[0]
    assert rarity[4] == 0


def test_exponential_tilt_moves_target_to_larger_covariates():
    x = torch.linspace(0, 1, 100)
    source, target = exponential_tilt_weights(x, strength=2.0)

    assert torch.isclose(source.sum(), torch.tensor(1.0, dtype=source.dtype))
    assert torch.isclose(target.sum(), torch.tensor(1.0, dtype=target.dtype))
    assert (target * x).sum() > (source * x).sum()
    assert torch.all(source > 0)
    assert torch.all(target > 0)


def test_shifted_splits_are_disjoint_reproducible_and_shifted():
    x = torch.arange(200)
    dataset = TensorDataset(x, x.float())

    def sample():
        return next(covariate_shift_split_iterator(dataset, x.float(), 1, 40, 60, 3.0, 7))

    (calibration, test), (calibration_again, test_again) = sample(), sample()
    assert torch.equal(calibration[0], calibration_again[0])
    assert torch.equal(test[0], test_again[0])
    assert set(calibration[0].tolist()).isdisjoint(test[0].tolist())
    assert test[0].float().mean() > calibration[0].float().mean()
