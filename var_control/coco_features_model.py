import torch
try:
    from torchtyping import TensorType
    from torchtyping import patch_typeguard
    from typeguard import typechecked
except ModuleNotFoundError:
    class TensorType:
        def __class_getitem__(cls, _args):
            return torch.Tensor

    def patch_typeguard() -> None:
        return None

    def typechecked(func=None, **_kwargs):
        if func is None:
            return lambda inner: inner
        return func
from var_control.coco_loader import CocoLoader

batch = None
classes = None

patch_typeguard()


@typechecked
def load_features(
    file_name: str,
) -> tuple[TensorType["batch", int], TensorType["batch", "classes", float]]:
    match torch.jit.load(file_name).state_dict():
        case {"image_ids": ids, "output": features}:
            return ids, features
        case _:
            raise ValueError("unknown format")


@typechecked
def load_features_and_ground_truth_resnet(
    feature_key: str,
) -> tuple[TensorType["batch", "classes", float], TensorType["batch", "classes", int]]:
    match feature_key:
        case "fasterrcnn_resnet50_fpn":
            file_name = "model/load_and_run/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case "tresnet_m":
            file_name = "model/load_and_run/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case _:
            raise ValueError(f"unknown feature_key: {feature_key}")

    loader = CocoLoader()
    ids, features = load_features(file_name)
    return features, loader.one_hot_labels(ids)


@typechecked
def load_features_and_ground_truth_tresnet(
    feature_key: str,
) -> tuple[TensorType["batch", "classes", float], TensorType["batch", "classes", int]]:
    match feature_key:
        case "fasterrcnn_resnet50_fpn":
            file_name = "model/load_and_run/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case "tresnet_m":
            file_name = "model/load_and_run/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case _:
            raise ValueError(f"unknown feature_key: {feature_key}")

    loader = CocoLoader()
    ids, features = load_features(file_name)
    return features, loader.one_hot_labels(ids)


@typechecked
def load_features_and_ground_truth_efficientnet(
    feature_key: str,
) -> tuple[TensorType["batch", "classes", float], TensorType["batch", "classes", int]]:
    match feature_key:
        case "fasterrcnn_resnet50_fpn":
            file_name = "model/load_and_run/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case "tresnet_m":
            file_name = "model/load_and_run/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case _:
            raise ValueError(f"unknown feature_key: {feature_key}")

    loader = CocoLoader()
    ids, features = load_features(file_name)
    return features, loader.one_hot_labels(ids)


@typechecked
def load_features_and_ground_truth_convnext(
    feature_key: str,
) -> tuple[TensorType["batch", "classes", float], TensorType["batch", "classes", int]]:
    match feature_key:
        case "fasterrcnn_resnet50_fpn":
            file_name = "model/load_and_run_convnext/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case "tresnet_m":
            file_name = "model/load_and_run_convnext/fasterrcnn_resnet50_fpn_coco_all_minmax.pt"
        case _:
            raise ValueError(f"unknown feature_key: {feature_key}")

    loader = CocoLoader()
    ids, features = load_features(file_name)
    return features, loader.one_hot_labels(ids)

