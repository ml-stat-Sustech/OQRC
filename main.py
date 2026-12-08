import math
import numpy as np
import scipy
from scipy.stats import ksone, ks_1samp, norm
from scipy.special import betaincinv
from scipy.optimize import bisect
import pandas as pd
from dataclasses import asdict, dataclass
from torch.utils.data import TensorDataset
import crossprob
import torch
from bisect import bisect_left
import argparse
from argparse import Namespace
import os
import pickle as pkl
import time
from datetime import datetime

from var_control.methods import (
    DKW,
    OrderStats,
)
from var_control.metric import sensitivity, balanced_accuracy, weighted_loss, false_discovery_proportion
from var_control.split import even_split_iterator, fixed_split_iterator
from var_control.covariate_shift import (
    coco_brightness_covariate,
    coco_class_rarity_covariate,
    covariate_shift_split_iterator,
    exponential_tilt_weights,
)
from var_control.utils import *
from var_control.bounds import *


def main(args):
    beta_lo = args.beta_lo
    beta_hi = args.beta_hi

    bound_list = [
        Bound("KS", ks_bound),
        Bound("BJ", berk_jones),
        Bound("One-sided-BJ", berk_jones_one_sided)
    ]

    if beta_hi < 1.0:
        bound_list.append(
            Bound("Two-sided-BJ", berk_jones_two_sided)
        )

    if args.loss == "FNP":
        loss_fn = lambda pred, y: 1 - sensitivity(pred, y)
        loss_type = "general"
        methods = [
            DKW,
            OrderStats,
        ]
    else:
        raise ValueError(f"Unexpected loss {args.loss}")

    save_dir = f"output/{args.dataset}_experiments"

    if args.dataset == "coco":
        from var_control.coco_features import (
            load_features_and_ground_truth,
            load_features_ground_truth_and_ids,
        )
        feature_key = "fasterrcnn_resnet50_fpn"
    elif args.dataset == "goemotions":
        from var_control.go_emotions_features import load_features_and_ground_truth
        feature_key = "bert"
    elif args.dataset == "polyp": 
        from var_control.coco_features import load_features_and_ground_truth
        feature_key = "fasterrcnn_resnet50_fpn"
    else:
        raise ValueError

    image_ids = None
    if args.dataset == "coco" and args.covariate_shift:
        z, y, image_ids = load_features_ground_truth_and_ids(feature_key)
    else:
        z, y = load_features_and_ground_truth(feature_key)

    n_val_datapoints = args.num_val_datapoints

    print("args:", args)
    print("no. datapoints:", z.shape[0])

    thresholds = torch.linspace(z.min().item(), z.max().item(), args.num_hypotheses)

    preds = predict(thresholds, z).permute(1, 0, 2)

    if args.loss == "FNP":
        loss = loss_fn(preds, y.unsqueeze(1))
    elif args.loss == "artificial":
        rows, cols = 5000, args.num_hypotheses
        loss = torch.rand(rows, cols)
        scales = torch.arange(cols, 0, -1, dtype=torch.float32) / cols
        loss = loss * scales

    save_string = f"{args.dataset}__{args.model}_{args.loss}_beta_lo_{beta_lo}_beta_hi_{beta_hi}_alpha_{args.alpha}_delta_{args.delta}_cal_data_{n_val_datapoints}_test_data_{args.num_test_datapoints}_num_trials_{args.num_trials}_lambda_size_{args.num_hypotheses}_monte_carlo_{args.num_mc}"
    method_dict = OrderedDict([(method.__name__, method) for method in methods])
    trial_results = []
    trial_idx = 0

    n_test_datapoints = args.num_test_datapoints
    beta_grid_size = args.grid_size

    if args.dataset == "coco":
        if args.model == "resnet": 
            z = torch.load("model/load_and_run_resnet/resnet_logits_minmax.pt")
            y = torch.load("model/load_and_run_resnet/resnet_labels.pt")
        elif args.model == "tresnet": 
            z = torch.load("model/load_and_run_tresnet/tresnet_logits_minmax.pt")
            y = torch.load("model/load_and_run_tresnet/tresnet_labels.pt")
        elif args.model == "convnext": 
            z = torch.load("model/load_and_run_convnext/convnext_logits_minmax.pt")
            y = torch.load("model/load_and_run_convnext/convnext_labels.pt")
        elif args.model == "efficientnet": 
            z = torch.load("model/load_and_run_efficientnet/efficientnet_logits_minmax.pt")
            y = torch.load("model/load_and_run_efficientnet/efficientnet_labels.pt")

    if args.dataset == "polyp":
        loss = np.load("data/polyp/polyp_0.0_1.0_1000_fnp_loss_table.npy")
        loss = torch.from_numpy(loss)
        pred_set_size = np.load("data/polyp/polyp_0.0_1.0_1000_fnp_size_table.npy")
        pred_set_size = torch.from_numpy(pred_set_size)
    else:
        pred_set_size = preds.sum(-1)

    experiment_dataset = TensorDataset(pred_set_size, loss)
    if args.covariate_shift:
        if args.dataset != "coco":
            raise ValueError("--covariate_shift is currently supported only for --dataset coco")
        if args.shift_type == "brightness":
            shift_covariate = coco_brightness_covariate(image_ids)
            shift_description = "brightness"
        elif args.shift_type == "class_frequency":
            shift_covariate, class_frequency = coco_class_rarity_covariate(y)
            shift_description = "class rarity (-log class prevalence)"
            print(
                f"COCO class prevalence range=[{class_frequency.min():.6f}, "
                f"{class_frequency.max():.6f}]"
            )
        else:
            raise ValueError(f"unknown covariate shift type: {args.shift_type}")
        split_iterator = covariate_shift_split_iterator(
            experiment_dataset,
            shift_covariate,
            args.num_trials,
            n_val_datapoints,
            n_test_datapoints,
            args.shift_strength,
        )
        save_string += f"_covariate_shift_{args.shift_type}_strength_{args.shift_strength:g}"
        source_weights, target_weights = exponential_tilt_weights(
            shift_covariate, args.shift_strength
        )
        print(
            f"covariate shift: {shift_description} exponential tilt, "
            f"strength={args.shift_strength:g}, "
            f"range=[{shift_covariate.min():.4f}, {shift_covariate.max():.4f}], "
            f"expected calibration mean={torch.dot(source_weights, shift_covariate.double()):.4f}, "
            f"expected test mean={torch.dot(target_weights, shift_covariate.double()):.4f}"
        )
    else:
        split_iterator = fixed_split_iterator(
            experiment_dataset, args.num_trials, n_val_datapoints
        )
    print(save_string)
    for train_sample, test_sample in tqdm(
            split_iterator,
            total=args.num_trials,
        ):
            trial_idx += 1
            train_batch = Batch([x.t() for x in train_sample], args.num_hypotheses)
            test_batch = Batch([x.t() for x in test_sample], args.num_hypotheses)
            X = train_batch.loss
            correction = X.shape[0]
            n = X.shape[-1]
            test_set_size_batch = test_batch.pred_size

            X_sort, _ = torch.sort(X, dim=1)
            second_dim = X_sort.shape[0]
            append_ones = torch.ones((second_dim, 1), dtype=X.dtype, device=X.device)
            X_sort1 = torch.cat([X_sort, append_ones], dim=1)

            # OQRC
            if args.covariate_shift:
                idx = torch.arange(test_batch.loss.size(1))
            else:
                idx = torch.randperm(test_batch.loss.size(1))[:n_test_datapoints]
            loss_sampled = test_batch.loss[:, idx]

            aucs = polya_urn_risk_quantile_mc_numpy(n_test_datapoints, X_sort1, phi_es(beta_lo, beta_hi), args.delta, n_sim=args.num_mc)
            hyp_ind = np.where(aucs <= args.alpha)[0]
            hyp_ind = hyp_ind[0] if len(hyp_ind) > 0 else -1
            auc = aucs[hyp_ind]
            test_loss = loss_sampled[hyp_ind]
            test_int_auc = integrate_quantiles(
                torch.Tensor(np.expand_dims(test_loss, 0)),
                phi_es(beta_lo, beta_hi)
            )[0]
            risk_gap = abs(args.alpha - test_int_auc)
            cov = 0
            if test_int_auc <= args.alpha:
                cov += 1
            pred_size = test_set_size_batch[:, idx][hyp_ind].float().mean()
            trial_results.append((trial_idx, "Ours", auc, test_int_auc, risk_gap, cov, pred_size))

            # CDRC
            aucs = distortion_risk_control(X_sort, beta_lo, args.delta)
            hyp_ind = np.where(aucs <= args.alpha)[0]
            hyp_ind = hyp_ind[0] if len(hyp_ind) > 0 else None
            auc = aucs[hyp_ind]
            test_loss = loss_sampled[hyp_ind]
            test_int_auc = integrate_quantiles(
                torch.Tensor(np.expand_dims(test_loss, 0)),
                phi_es(beta_lo, beta_hi)
            )[0]
            risk_gap = abs(args.alpha - test_int_auc)
            cov = 0
            if test_int_auc <= args.alpha:
                cov += 1
            pred_size = test_set_size_batch[:, idx][hyp_ind].float().mean()
            trial_results.append((trial_idx, "DRC", auc, test_int_auc, risk_gap, cov, pred_size))

            # bound method
            for bound_item in bound_list:
                bound_name = bound_item.name
                bound_fn = bound_item.bound_fn

                if bound_item.b is not None:
                    b = bound_item.b
                else:
                    if bound_name in ["KS", "BJ"]:
                        b = bound_fn(n, args.delta/correction)
                    elif bound_name == "One-sided-BJ":
                        b = bound_fn(n, args.delta/correction, q_min=beta_lo)
                    elif bound_name == "Two-sided-BJ":
                        b = bound_fn(n, args.delta/correction, q_min=beta_lo, q_max=beta_hi)
                    else:
                        raise ValueError
                    bound_item.b = b

                aucs = integrate_quantiles(X, phi_es(beta_lo, beta_hi))
                hyp_ind = np.argmin(aucs)
                auc = np.min(aucs)

                test_loss = loss_sampled[hyp_ind]
                X_sorted = np.sort(X, axis=-1)
                test_cdf = ecdf(X_sorted[hyp_ind], test_loss)

                test_int_auc = integrate_quantiles(
                    torch.Tensor(np.expand_dims(test_loss, 0)),
                    phi_es(beta_lo, beta_hi)
                )[0]

                risk_gap = abs(args.alpha - test_int_auc)
                cov = 0
                if test_int_auc <= args.alpha:
                    cov += 1
                pred_size = test_set_size_batch[:, idx][hyp_ind].float().mean()
                trial_results.append((trial_idx, bound_name, auc, test_int_auc, risk_gap, cov, pred_size))

            # param method
            for method_name, method in method_dict.items():
                beta_vals = np.linspace(beta_lo, beta_hi, beta_grid_size)

                if hasattr(method, "fit_front"):
                    bounded_region = method.fit_front(
                        train_batch.loss, args.delta/beta_grid_size, beta_vals
                    ).numpy()
                    mean_alpha = math.nan
                else:
                    raise NotImplementedError

                assert bounded_region.shape[-1] == beta_grid_size
                assert bounded_region.max().item()<=1.0
                aucs = integrate_quantiles(bounded_region, phi_es(beta_lo, beta_hi))
                hyp_ind = np.argmin(aucs)
                auc = aucs[hyp_ind].item()

                test_loss = loss_sampled[hyp_ind]

                test_int_auc = integrate_quantiles(
                    torch.Tensor(np.expand_dims(test_loss, 0)),
                    phi_es(beta_lo, beta_hi)
                )[0]

                risk_gap = abs(args.alpha - test_int_auc)
                cov = 0
                if test_int_auc <= args.alpha:
                    cov += 1
                pred_size = test_set_size_batch[:, idx][hyp_ind].float().mean()
                trial_results.append((trial_idx, method_name+"Bonferroni", auc, test_int_auc, risk_gap, cov, pred_size))

    results_df = pd.DataFrame(
        trial_results,
        columns=["trial", "method", "guaranteed_auc", "empirical_auc", "risk_gap", "coverage", "prediction_set_size"]
    )
    grouped = results_df.drop(columns="trial").groupby("method")
    average_df = grouped.mean()
    std_df = grouped.std()
    if args.save_result:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = "experiment_results"
        os.makedirs(save_dir, exist_ok=True)
        save_string1 = save_string + f"_{timestamp}.csv"
        raw_results_strings = "raw_results_" + save_string1
        average_results_strings = "average_results_" + save_string1
        std_results_strings = "std_results_" + save_string1
        results_df.to_csv(
            os.path.join(save_dir, raw_results_strings),
            index=False
        )
        average_df.to_csv(
            os.path.join(save_dir, average_results_strings)
        )
        std_df.to_csv(
            os.path.join(save_dir, std_results_strings)
        )
        excel_results_strings = "experiment_summary_" + save_string + f"_{timestamp}.xlsx"
        excel_path = os.path.join(save_dir, excel_results_strings)
        with pd.ExcelWriter(excel_path) as writer:
            results_df.to_excel(writer, sheet_name="raw_results", index=False)
            average_df.to_excel(writer, sheet_name="average")
            std_df.to_excel(writer, sheet_name="std")
    print(f"Mean:\n{average_df}\n")
    print(f"Std:\n{std_df}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run experiments")
    parser.add_argument(
        "--loss", type=str, default="FNP", help="Loss function"
    )
    parser.add_argument(
        "--num_hypotheses",
        type=int,
        default=1000,
        help="number of hypotheses (default: 1000)",
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=1000,
        help="number of random splits (default: 1000)",
    )
    parser.add_argument(
        "--num_mc",
        type=int,
        default=10000,
        help="number of monte carlo (default: 10000)",
    )
    parser.add_argument(
        "--num_val_datapoints",
        type=int,
        default=200,
        help="number of validation datapoints (default: 200)",
    )
    parser.add_argument(
        "--num_test_datapoints",
        type=int,
        default=500,
        help="number of test datapoints (default: 500)",
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        default=100,
        help="size of beta grid",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.1,
        help="acceptable coverage of error (default: 0.1)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.4,
        help="acceptable upper bound of error (default: 0.4)",
    )
    parser.add_argument(
        "--beta_lo",
        type=float,
        default=0.85,
        help="minimum quantile in interval",
    )
    parser.add_argument(
        "--beta_hi",
        type=float,
        default=0.95,
        help="maximum quantile in interval",
    )
    parser.add_argument(
        "--save_result",
        type=bool,
        default=False,
        help="store results"
    )
    parser.add_argument(
        "--dataset",
        default="coco",
        help="dataset for experiments"
    )
    parser.add_argument(
        "--model",
        default="tresnet",
        help="model, only valid when dataset is coco"
    )
    parser.add_argument(
        "--covariate_shift",
        default=False,
        help="use brightness-tilted COCO calibration and test distributions",
    )
    parser.add_argument(
        "--shift_strength",
        type=float,
        default=2.0,
        help="strength of the COCO distribution shift (default: 2.0)",
    )
    parser.add_argument(
        "--shift_type",
        choices=["brightness", "class_frequency"],
        default="brightness",
        help="COCO shift construction (default: brightness)",
    )
    args = parser.parse_args()
    main(args)
