"""Two-view mask geometry utilities used in the PI-SFL workflow.

This module exposes the geometric preprocessing functions used to obtain
per-view descriptors from RGB-derived foreground masks.
"""
import math
import cv2
import numpy as np


def segment_food_object(image_rgb):
    """Create a foreground mask using HSV thresholds and morphology."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((value > 35) & (saturation > 25)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros(mask.shape, dtype=np.uint8)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) > 50:
            cv2.drawContours(clean, [contour], -1, 255, thickness=-1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)
    return (clean > 0).astype(np.uint8)


def extract_features_from_mask(mask):
    """Extract 17 geometric descriptors from one binary foreground mask."""
    if mask is None:
        return None
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8) * 255
    h_img, w_img = mask_u8.shape[:2]
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)
    bbox_area = float(w * h)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    if area <= 0 or bbox_area <= 0 or h_img <= 0 or w_img <= 0:
        return None
    equivalent_diameter = math.sqrt(4.0 * area / math.pi)
    eps = 1e-8
    return {
        "bbox_x": float(x), "bbox_y": float(y),
        "bbox_w_px": float(w), "bbox_h_px": float(h),
        "bbox_area_px": bbox_area, "mask_area_px": area,
        "perimeter_px": perimeter,
        "bbox_w_norm": w / w_img, "bbox_h_norm": h / h_img,
        "bbox_area_norm": bbox_area / (w_img * h_img),
        "mask_area_norm": area / (w_img * h_img),
        "perimeter_norm": perimeter / (2.0 * (w_img + h_img)),
        "aspect_ratio": w / max(h, eps), "extent": area / max(bbox_area, eps),
        "solidity": area / max(hull_area, eps),
        "circularity": (4.0 * math.pi * area) / (perimeter ** 2 + eps),
        "equivalent_diameter_norm": equivalent_diameter / max(w_img, h_img),
    }
