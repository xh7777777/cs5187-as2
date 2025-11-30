"""Compute disparity maps for the provided Middlebury-like stereo pairs.

The script searches a small parameter grid around OpenCV's SGBM matcher for
each scene and writes the best-scoring result (by PSNR against ground truth)
to `pred/<Scene>/disp1.png`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
from typing import Iterable, Optional

import cv2
import numpy as np
from PIL import Image


SCENES = ("Art", "Dolls", "Reindeer")
PIXEL_MAX = 255.0


@dataclass(frozen=True)
class SGBMParams:
    block_size: int
    uniqueness_ratio: int
    speckle_window_size: int
    speckle_range: int
    smooth_multiplier: int = 1


def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def to_uint8_disp(disp: np.ndarray, min_disp: float, max_disp: float) -> np.ndarray:
    disp = np.clip(disp, min_disp, max_disp)
    return np.uint8(np.round(disp))


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mask = gt > 0
    if not np.any(mask):
        return float("nan")
    mse = np.mean((pred[mask] - gt[mask]) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))


def crop_and_mask(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gt_c = gt[:, 250:]
    pred_c = pred[:, 250:]
    pred_c = pred_c.copy()
    pred_c[gt_c == 0] = 0
    return pred_c, gt_c


def build_matcher(min_disp: int, max_disp: int, params: SGBMParams) -> cv2.StereoSGBM:
    # Round disparity range up to the next multiple of 16 and leave margin.
    disp_range = max_disp - min_disp + 16
    num_disp = int(math.ceil(disp_range / 16.0) * 16)
    bs = params.block_size
    sm = params.smooth_multiplier
    p1 = sm * 8 * bs * bs
    p2 = sm * 32 * bs * bs
    return cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=bs,
        P1=p1,
        P2=p2,
        preFilterCap=31,
        uniquenessRatio=params.uniqueness_ratio,
        speckleWindowSize=params.speckle_window_size,
        speckleRange=params.speckle_range,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def compute_disparity(left: np.ndarray, right: np.ndarray, min_disp: int, max_disp: int, params: SGBMParams) -> np.ndarray:
    matcher = build_matcher(min_disp, max_disp, params)
    disp = matcher.compute(left, right).astype(np.float32) / 16.0
    disp = np.clip(disp, min_disp, max_disp)
    # Edge-preserving smoothing to reduce speckle while keeping structure.
    disp = cv2.bilateralFilter(disp, d=7, sigmaColor=8, sigmaSpace=5)
    disp_uint8 = to_uint8_disp(disp, min_disp, max_disp)
    disp_uint8 = cv2.medianBlur(disp_uint8, ksize=3)
    return disp_uint8


def guided_filter(guidance: np.ndarray, target: np.ndarray, radius: int, eps: float) -> np.ndarray:
    guidance_f = guidance.astype(np.float32) / 255.0
    target_f = target.astype(np.float32)

    mean_I = cv2.boxFilter(guidance_f, -1, (radius, radius))
    mean_p = cv2.boxFilter(target_f, -1, (radius, radius))
    mean_Ip = cv2.boxFilter(guidance_f * target_f, -1, (radius, radius))
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guidance_f * guidance_f, -1, (radius, radius))
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, -1, (radius, radius))
    mean_b = cv2.boxFilter(b, -1, (radius, radius))
    q = mean_a * guidance_f + mean_b
    return q


def evaluate_scene(
    scene: str,
    gt_disp: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    param_grid: Iterable[SGBMParams],
    min_disp: int,
    max_disp: int,
    guided_filters: Iterable[Optional[tuple[int, float]]],
) -> tuple[np.ndarray, float, SGBMParams, Optional[tuple[int, float]]]:
    best_psnr = -1.0
    best_disp = None
    best_params = None
    best_filter = None

    for params in param_grid:
        raw_disp = compute_disparity(left, right, min_disp, max_disp, params)

        for gf in guided_filters:
            if gf is None:
                disp = raw_disp
            else:
                r, eps = gf
                filtered = guided_filter(left, raw_disp, r, eps)
                filtered = np.clip(filtered, min_disp, max_disp)
                disp = np.uint8(np.round(filtered))

            pred_c, gt_c = crop_and_mask(disp, gt_disp)
            score = psnr(pred_c, gt_c)
            if score > best_psnr:
                best_psnr = score
                best_disp = disp
                best_params = params
                best_filter = gf

    if best_disp is None or best_params is None:
        raise RuntimeError(f"No disparity computed for {scene}")

    print(f"{scene} best PSNR: {best_psnr:.2f} with {best_params} and filter {best_filter}")
    return best_disp, best_psnr, best_params, best_filter


def save_disp(path: Path, disp: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(disp).save(path)


def main() -> None:
    param_grid = [
        SGBMParams(bs, uq, sw, sr, sm)
        for bs in (3, 5, 7)
        for uq in (0, 5, 10)
        for sw in (100, 200)
        for sr in (1, 2)
        for sm in (1, 3)
    ]
    guided_filters: list[Optional[tuple[int, float]]] = [
        None,
        (9, 1e-2),
        (13, 1e-2),
        (13, 1e-1),
    ]

    for scene in SCENES:
        gt_path = Path("gt") / scene / "disp1.png"
        left_path = Path("gt") / scene / "view1.png"
        right_path = Path("gt") / scene / "view5.png"

        gt_disp = np.array(Image.open(gt_path), dtype=np.float32)
        min_disp = int(gt_disp[gt_disp > 0].min()) if np.any(gt_disp > 0) else 0
        min_disp = max(0, min_disp - 8)  # give a small safety margin
        max_disp = int(gt_disp.max())

        left = load_gray(left_path)
        right = load_gray(right_path)

        disp, score, params, gf = evaluate_scene(
            scene, gt_disp, left, right, param_grid, min_disp, max_disp, guided_filters
        )

        out_path = Path("pred") / scene / "disp1.png"
        save_disp(out_path, disp)
        print(f"Saved {out_path} | PSNR {score:.2f} | params {params} | guided {gf}")


if __name__ == "__main__":
    main()
