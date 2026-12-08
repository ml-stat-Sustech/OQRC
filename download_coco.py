#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, Optional

import requests
import torch
from pycocotools.coco import COCO
from tqdm import tqdm


ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
COCO_DIR = "data/coco_2014"
VAL_2K_DIR = f"{COCO_DIR}/val_2k"
IMAGES_DIR = f"{VAL_2K_DIR}/images"
ANNOTATIONS_FILE = f"{COCO_DIR}/instances_val2014.json"
LABELS_FILE = f"{VAL_2K_DIR}/labels.json"


class OutputContainer(torch.nn.Module):
    def __init__(self, image_ids: torch.Tensor, output: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("image_ids", image_ids)
        self.register_buffer("output", output)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.image_ids, self.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download COCO and extract image-level scores")
    parser.add_argument("--num-images", type=int, default=2000, help="Number of validation images to use")
    parser.add_argument("--batch-size", type=int, default=4, help="Detection inference batch size")
    parser.add_argument("--max-workers", type=int, default=32, help="Parallel image download workers")
    return parser.parse_args()


def ensure_directories() -> None:
    os.makedirs(IMAGES_DIR, exist_ok=True)


def ensure_annotations() -> None:
    if os.path.exists(ANNOTATIONS_FILE):
        print("Already have annotation file.")
        return

    zip_path = f"{COCO_DIR}/annotations_trainval2014.zip"
    urllib.request.urlretrieve(ANNOTATIONS_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(COCO_DIR)

    os.rename(f"{COCO_DIR}/annotations/instances_val2014.json", ANNOTATIONS_FILE)
    os.remove(zip_path)


def select_image_ids(coco: COCO, num_images: int) -> list[int]:
    all_img_ids = sorted(coco.getImgIds())
    selected_img_ids = all_img_ids[:num_images]
    return selected_img_ids


def download_image(coco: COCO, img_id: int) -> tuple[int, Optional[str]]:
    img_info = coco.loadImgs(img_id)[0]
    img_filename = img_info["file_name"]
    img_path = f"{IMAGES_DIR}/{img_filename}"

    if os.path.exists(img_path):
        return img_id, None

    try:
        response = requests.get(img_info["coco_url"], timeout=20)
        if response.status_code != 200:
            return img_id, f"HTTP {response.status_code}"
        with open(img_path, "wb") as f:
            f.write(response.content)
        return img_id, None
    except Exception as exc:
        return img_id, str(exc)


def download_images(coco: COCO, image_ids: Iterable[int], max_workers: int) -> None:
    print("Downloading...")
    failed_downloads: list[tuple[int, str]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(download_image, coco, img_id): img_id for img_id in image_ids
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            img_id, error = future.result()
            if error is not None:
                failed_downloads.append((img_id, error))

    if failed_downloads:
        print(f"Fail number: {len(failed_downloads)}")
    else:
        print("Done.")


def save_labels_json(coco: COCO, image_ids: list[int]) -> None:
    categories = coco.loadCats(coco.getCatIds())

    annotations = []
    for img_id in image_ids:
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        for ann in anns:
            annotations.append(
                {
                    "image_id": ann["image_id"],
                    "category_id": ann["category_id"],
                }
            )

    images = []
    for img_id in image_ids:
        img_info = coco.loadImgs(img_id)[0]
        images.append({"id": img_info["id"], "file_name": img_info["file_name"]})

    with open(LABELS_FILE, "w") as f:
        json.dump(
            {
                "categories": categories,
                "images": images,
                "annotations": annotations,
            },
            f,
        )


def main() -> None:
    args = parse_args()
    ensure_directories()
    ensure_annotations()

    coco = COCO(ANNOTATIONS_FILE)
    selected_img_ids = select_image_ids(coco, args.num_images)

    download_images(coco, selected_img_ids, args.max_workers)

    save_labels_json(coco, selected_img_ids)

    print("Done.")


if __name__ == "__main__":
    main()
