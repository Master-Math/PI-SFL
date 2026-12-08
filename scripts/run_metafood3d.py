
#!/usr/bin/env python
"""Prepare paired MetaFood3D RGB images and extract geometric descriptors for PI-SFL.

This utility indexes two selected views per food object, segments each image,
and exports per-view shape and size descriptors for downstream analysis.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

SEED = 42
VIEW_1_INDEX = 0
VIEW_2_INDEX = 50
TARGET_COL = "Volume_cm3"

DATA_ROOT = Path(os.environ.get("METAFOOD3D_ROOT", "./data/MetaFood3D")).expanduser()
IMAGE_DIR = DATA_ROOT / "Blender_render_images"
NUTRITION_PATH = DATA_ROOT / "complete_dataset_nutrition_v2.xlsx"
OUTPUT_DIR = Path(os.environ.get("PISFL_METAFOOD3D_OUTPUT", "./outputs/metafood3d_geometry")).expanduser()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_original_dir(object_name, food_type):
    base = IMAGE_DIR / str(object_name) / str(food_type)
    if not base.exists():
        return None
    hits = list(base.rglob("Original"))
    return hits[0] if hits else None


def get_two_view_paths(original_dir):
    if original_dir is None:
        return None, None
    images = sorted(Path(original_dir).glob("*.png"))
    if len(images) <= max(VIEW_1_INDEX, VIEW_2_INDEX):
        return None, None
    return images[VIEW_1_INDEX], images[VIEW_2_INDEX]


def build_data_index():
    if not NUTRITION_PATH.exists():
        raise FileNotFoundError(NUTRITION_PATH)
    raw = pd.read_excel(NUTRITION_PATH)
    raw["Volume"] = pd.to_numeric(raw["Volume"], errors="coerce")
    raw = raw.dropna(subset=["Volume"]).copy()
    raw = raw[raw["Volume"] > 0].copy()

    rows = []
    for _, row in tqdm(raw.iterrows(), total=len(raw), desc="Indexing MetaFood3D"):
        obj = row["Object_name"]
        food_type = row["Food_Type"]
        original_dir = find_original_dir(obj, food_type)
        p1, p2 = get_two_view_paths(original_dir)
        if p1 is None or p2 is None:
            continue
        if not p1.exists() or not p2.exists():
            continue
        rows.append({
            "Object_name": obj,
            "Food_Type": food_type,
            "Volume_cm3": float(row["Volume"]),
            "view1_path": str(p1),
            "view2_path": str(p2),
            "view1_index": VIEW_1_INDEX,
            "view2_index": VIEW_2_INDEX,
        })
    return pd.DataFrame(rows).reset_index(drop=True)


def read_image_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def segment_food_object(image_rgb):
    h, w = image_rgb.shape[:2]
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    _, saturation, value = cv2.split(hsv)
    mask = ((value > 35) & (saturation > 25)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros((h, w), dtype=np.uint8)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 50:
            cv2.drawContours(clean, [largest], -1, 255, thickness=-1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)
    return (clean > 0).astype(np.uint8)


def extract_features_from_mask(mask):
    h_img, w_img = mask.shape[:2]
    mask_u8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    bbox_area = float(w * h)
    if bbox_area <= 0 or h_img <= 0 or w_img <= 0 or area <= 0:
        return None
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    equivalent_diameter = math.sqrt(4.0 * area / math.pi)
    return {
        "bbox_x": float(x),
        "bbox_y": float(y),
        "bbox_w_px": float(w),
        "bbox_h_px": float(h),
        "bbox_area_px": bbox_area,
        "mask_area_px": area,
        "perimeter_px": perimeter,
        "bbox_w_norm": w / w_img,
        "bbox_h_norm": h / h_img,
        "bbox_area_norm": bbox_area / (w_img * h_img),
        "mask_area_norm": area / (w_img * h_img),
        "perimeter_norm": perimeter / (2.0 * (w_img + h_img)),
        "aspect_ratio": w / h if h > 0 else 0.0,
        "extent": area / bbox_area,
        "solidity": area / hull_area if hull_area > 0 else 0.0,
        "circularity": (4.0 * math.pi * area) / (perimeter ** 2 + 1e-8),
        "equivalent_diameter_norm": equivalent_diameter / max(w_img, h_img),
    }


def build_descriptor_row(row):
    image1 = read_image_rgb(row["view1_path"])
    image2 = read_image_rgb(row["view2_path"])
    mask1 = segment_food_object(image1)
    mask2 = segment_food_object(image2)
    feat1 = extract_features_from_mask(mask1)
    feat2 = extract_features_from_mask(mask2)
    if feat1 is None or feat2 is None:
        return None

    result = row.to_dict()
    for key, value in feat1.items():
        result[f"v1_{key}"] = value
    for key, value in feat2.items():
        result[f"v2_{key}"] = value
    return result


def main():
    print("MetaFood3D root:", DATA_ROOT.resolve())
    index = build_data_index()
    rows = []
    failures = []
    for row in tqdm(index.to_dict("records"), total=len(index), desc="Extracting descriptors"):
        result = build_descriptor_row(row)
        if result is None:
            failures.append(row["Object_name"])
        else:
            rows.append(result)

    features = pd.DataFrame(rows)
    out = OUTPUT_DIR / "metafood3d_two_view_descriptors.csv"
    features.to_csv(out, index=False)
    pd.DataFrame({"failed_sample": failures}).to_csv(
        OUTPUT_DIR / "descriptor_extraction_failures.csv", index=False
    )
    print("Samples:", len(features))
    print("Objects:", features["Object_name"].nunique() if len(features) else 0)
    print("Descriptor columns:", 34)
    print("Saved:", out)


if __name__ == "__main__":
    main()
