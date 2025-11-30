from pathlib import Path
import math

import numpy as np
from PIL import Image


PIXEL_MAX = 255.0
SCENES = ("Art", "Dolls", "Reindeer")


def load_disparity(path: Path) -> np.ndarray:
    """Load a disparity map as a float array."""

    return np.array(Image.open(path), dtype=np.float32)


def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))


def evaluate() -> dict[str, float]:
    results: dict[str, float] = {}

    for scene in SCENES:
        gt_path = Path("gt") / scene / "disp1.png"
        pred_path = Path("pred") / scene / "disp1.png"

        gt_img = load_disparity(gt_path)
        pred_img = load_disparity(pred_path)

        # Crop the left border and zero-out invalid ground-truth regions.
        gt_img = gt_img[:, 250:]
        pred_img = pred_img[:, 250:]
        pred_img[gt_img == 0] = 0

        score = psnr(pred_img, gt_img)
        results[scene] = score

        if math.isfinite(score):
            print(f"{scene}: {score:.4f}")
        else:
            print(f"{scene}: inf")

    return results


if __name__ == "__main__":
    evaluate()
